# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from copy import deepcopy
from dataclasses import dataclass
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from shlex import split
from typing import cast

import pytest
import yaml

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


AMD_MERGE_PIPELINE = Path(".buildkite/amd/test-amd-merge.yml")
AMD_NIGHTLY_PIPELINE = Path(".buildkite/amd/test-amd-nightly.yml")
AMD_WEEKLY_PIPELINE = Path(".buildkite/amd/test-amd-weekly.yml")
AMD_READY_PIPELINE = Path(".buildkite/amd/test-amd-ready.yml")
AMD_BOOTSTRAP = Path(".buildkite/amd/scripts/bootstrap-amd-omni.sh")
AMD_COLLECTION_GUARD = Path(".buildkite/amd/scripts/assert-pytest-collection.sh")
R2_01_EXPECTED_COUNT = 1560
AMD_SOURCE_DEPENDENCIES = Path(".buildkite/common/ci_source_file_dependencies.yml")
AMD_SUITE_COMBINER = Path(__file__).resolve().parents[2] / ".buildkite/amd/scripts/combine_test_suites.py"
AMD_RUNNER = Path(".buildkite/amd/scripts/run-amd-test.sh")
AMD_TEMPLATE = Path(".buildkite/amd/test-template-amd-omni.j2")
AMD_OMNI_PROCESSOR_RUNNER = Path(".buildkite/amd/scripts/run-omni-processor-test.sh")
AR_PAGED_ATTENTION_LABEL = "ROCm · AR Diffusion Paged Attention GPU Test"
DIFFUSION_GROUP = ":card_index_dividers: Diffusion Test"
AR_PAGED_ATTENTION_MARKERS = "core_model and rocm and MI325 and cards_1"
MODEL_EXECUTOR_CPU_MARKERS = "core_model and cpu and not omni"
PERSONAPLEX_TEMPORAL_LABEL = "Simple · PersonaPlex Temporal Streaming Test"
PERSONAPLEX_TEMPORAL_PATH = "tests/model_executor/models/personaplex/test_temporal_streaming_hoist.py"
PERSONAPLEX_TEMPORAL_STRESS_NODES = [
    f"{PERSONAPLEX_TEMPORAL_PATH}::test_mimi_streaming_step_matches_legacy_end_to_end",
]
PERSONAPLEX_TEMPORAL_ARTIFACTS = "artifacts/personaplex-temporal-streaming/**/*"
DIFFUSION_CPU_MARKERS = (
    "core_model and cpu and not (cards_2 or cards_3 or cards_4 or cards_5 or cards_6 or cards_7 or cards_8)"
)
DIFFUSION_CPU_ARTIFACTS = "artifacts/amd-cpu-suites/**/*"
DIFFUSION_SLOW_CPU_LABEL = "Simple · Diffusion Slow CPU Test"
DIFFUSION_SLOW_CPU_ARTIFACTS = "artifacts/amd-cpu-suites/**/*"
DIFFUSION_SLOW_CPU_NODES = [
    "tests/diffusion/distributed/test_wan_vae_fastpath_install.py"
    "::test_omni_wan_vae_decode_override_is_bitwise_exact[dtype0]",
    "tests/diffusion/distributed/test_wan_vae_fastpath_install.py"
    "::test_omni_wan_vae_decode_override_is_bitwise_exact[dtype1]",
    "tests/diffusion/distributed/test_wan_decoder_fast_path.py::test_sharded_fast_path_on_every_rank[True-exact]",
    "tests/diffusion/models/lingbot_world/test_pipeline_lingbot_world.py"
    "::test_condition_continues_real_causal_vae_beyond_initial_horizon",
    "tests/diffusion/models/lingbot_world/test_pipeline_lingbot_world.py"
    "::test_condition_encoder_stops_at_its_fixed_point_and_restarts_with_the_session",
]
OMNI_PROCESSOR_FULL_LABEL = "Simple · Omni Processor Test"
OMNI_PROCESSOR_SMOKE_LABEL = "Simple · Omni Processor Snapshot Smoke"
OMNI_PROCESSOR_TEST = "tests/model_executor/models/test_omni_processing.py"
OMNI_PROCESSOR_TIMING_ENV = "VLLM_OMNI_AMD_PROCESSOR_TIMING"
QWEN_IMAGE_SMOKE_LABEL = "Qwen-Image Official-Weight Smoke"
QWEN_IMAGE_SMOKE_NODE = "tests/e2e/online_serving/test_qwen_image.py::test_text_to_image_001[default]"
NIGHTLY_CROSS_PIPELINE_PARITY_OWNER_LABELS = (
    "Wan2.2 Diffusers Backend Similarity",
    "Qwen-Image Diffusers Accuracy",
)
NIGHTLY_BLOCKING_COLLECTIVE_JOBS = (
    ("Diffusion Exchange, Ring and CFG Parity · 2 GPUs", "mi300_2", "diffusion_collective_parity"),
    ("Diffusion Exchange and Ring Parity · 4 GPUs", "mi300_4", "diffusion_collective_parity"),
    (
        "Diffusion CFG and Pipeline Parallel Parity · 3 Ranks on 4 GPUs",
        "mi300_4",
        ["diffusion_collective_parity", "diffusion_pipeline_parallel_parity"],
    ),
)
NIGHTLY_BLOCKING_FULL_MODEL_LABELS = (
    "Qwen3-TTS Base Full-Model Expansion",
    "Qwen3-TTS CustomVoice Full-Model Expansion",
    "MiniCPM-o Offline Full-Model Modalities",
    "MiniCPM-o Online Full-Model Modalities",
)
TINY_DIFFUSION_PATH = "tests/model_tests/diffusion/test_common_offline.py"
TINY_DIFFUSION_STABLE_4GPU_CASES = (
    "test_pipeline_on_supported_tasks[SanaVideoPipeline[tensor_parallel+cfg_parallel]]",
    "test_pipeline_on_supported_tasks[SanaVideoPipeline[sequence_parallel+cfg_parallel]]",
    "test_pipeline_on_supported_tasks[SanaVideoPipeline[tensor_parallel+sequence_parallel]]",
    "test_pipeline_on_supported_tasks[SanaImageToVideoPipeline[tensor_parallel+cfg_parallel]]",
    "test_pipeline_on_supported_tasks[SanaImageToVideoPipeline[sequence_parallel+cfg_parallel]]",
    "test_pipeline_on_supported_tasks[LongCatImageEditPipeline[cfg_parallel+tensor_parallel+cpu_offload]]",
    "test_pipeline_on_supported_tasks[Flux2Pipeline[cfg_parallel+sequence_parallel+cpu_offload]]",
    "test_pipeline_on_supported_tasks[Flux2Pipeline[tensor_parallel+vae_patch_parallel]]",
    "test_pipeline_on_supported_tasks[StableDiffusion3Pipeline[cfg_parallel+tensor_parallel+cpu_offload]]",
)
TINY_DIFFUSION_STARTUP_4GPU_CASES = (
    "test_pipeline_on_supported_tasks[Flux2KleinPipeline[cfg_parallel+tensor_parallel+cpu_offload]]",
    "test_pipeline_on_supported_tasks[LongCatImagePipeline[cfg_parallel+tensor_parallel+cpu_offload]]",
    "test_pipeline_on_supported_tasks[LTX2Pipeline[cfg_parallel+tensor_parallel+cpu_offload]]",
)
TINY_DIFFUSION_JOBS = (
    (
        "ROCm · Tiny Diffusion Multi-GPU · 2-GPU",
        "mi300_2",
        16,
        "full_model and diffusion and rocm and MI325 and cards_2 and not nvidia_only",
        "artifacts/rocm-tiny-diffusion-2gpu/**/*",
    ),
    (
        "ROCm · Tiny Diffusion Multi-GPU · 4-GPU",
        "mi300_4",
        3,
        "full_model and diffusion and rocm and MI325 and cards_4 and not nvidia_only",
        "artifacts/rocm-tiny-diffusion-4gpu/**/*",
    ),
    (
        "ROCm · Tiny Diffusion Multi-GPU · 4-GPU Stable",
        "mi300_4",
        9,
        "full_model and diffusion and rocm and MI325 and cards_4 and not nvidia_only",
        "artifacts/rocm-tiny-diffusion-4gpu-stable/**/*",
    ),
)
ENTRYPOINTS_FULL_SELECTOR = "full_model and omni and rocm and MI325 and cards_2 and not nvidia_only"
ENTRYPOINTS_FULL_NIGHTLY_JOBS = (
    (
        "Qwen3-Omni Duplex Playback",
        "tests/entrypoints/openai_api/test_qwen3_omni_duplex_playback.py::"
        "TestQwen3OmniDuplexPlayback::test_speech_interrupts_playback_full",
        40,
        "omni_qwen3_omni_duplex_playback_function",
        "artifacts/rocm-qwen3-omni-duplex-playback/**/*",
        "ROCM_QWEN3_OMNI_DUPLEX_ARTIFACT_DIR",
        "Expected exactly 40 executed Qwen3-Omni duplex playback tests",
    ),
    (
        "BAGEL Sleep Mode",
        "tests/entrypoints/test_omni_sleep_mode.py::TestBagelDiffusionSleepMode",
        3,
        "omni_bagel_sleep_function",
        "artifacts/rocm-bagel-sleep/**/*",
        "ROCM_BAGEL_SLEEP_ARTIFACT_DIR",
        "Expected exactly three executed BAGEL sleep-mode tests",
    ),
)

COMBINER_SPEC = spec_from_file_location("combine_test_suites", AMD_SUITE_COMBINER)
assert COMBINER_SPEC is not None and COMBINER_SPEC.loader is not None
COMBINER = module_from_spec(COMBINER_SPEC)
COMBINER_SPEC.loader.exec_module(COMBINER)


@cache
def _parse_yaml(source: str) -> dict:
    return yaml.safe_load(source)


def _load_yaml(path: Path) -> dict:
    # Cache by content to observe edited files, while isolating mutable callers.
    return deepcopy(_parse_yaml(path.read_text(encoding="utf-8")))


def _find_step(label: str, pipeline_path: Path = AMD_MERGE_PIPELINE) -> dict:
    pipeline = _load_yaml(pipeline_path)

    def walk(steps: list[dict]) -> dict | None:
        for step in steps:
            if step.get("label") == label:
                return step
            if nested := walk(step.get("steps", [])):
                return nested
        return None

    step = walk(pipeline.get("steps", []))
    assert step is not None, f"missing AMD pipeline step: {label}"
    return step


def _find_group(label: str, pipeline_path: Path) -> dict:
    pipeline = _load_yaml(pipeline_path)
    group = next((step for step in pipeline.get("steps", []) if step.get("group") == label), None)
    assert group is not None, f"missing AMD pipeline group: {label}"
    return group


def _walk_steps(steps: list[dict]):
    for step in steps:
        yield step
        yield from _walk_steps(step.get("steps", []))


_MARK_EXPRESSION = re.compile(r"(?:^|\s)-m\s+(['\"])(.*?)\1", re.DOTALL)


def _marker_expressions(step: dict) -> list[str]:
    return [match.group(2) for command in step.get("commands", []) for match in _MARK_EXPRESSION.finditer(command)]


def _amd_marker_selector_inventory(marker: str) -> set[tuple[Path, str, str]]:
    return {
        (pipeline_path, step["label"], expression)
        for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE)
        for step in _walk_steps(_load_yaml(pipeline_path)["steps"])
        for expression in _marker_expressions(step)
        if re.search(rf"\b{re.escape(marker)}\b", expression)
    }


def _steps_selecting_node(pipeline_path: Path, node: str) -> list[dict]:
    pipeline = _load_yaml(pipeline_path)
    return [
        step
        for step in _walk_steps(pipeline["steps"])
        if any(node in split(command) for command in step.get("commands", []))
    ]


@pytest.mark.parametrize("label", NIGHTLY_CROSS_PIPELINE_PARITY_OWNER_LABELS)
def test_cross_pipeline_parity_nightly_owner_is_blocking(label: str) -> None:
    pipeline = yaml.safe_load(AMD_NIGHTLY_PIPELINE.read_text(encoding="utf-8"))
    matches = [step for step in _walk_steps(pipeline["steps"]) if step.get("label") == label]

    assert len(matches) == 1
    step = matches[0]
    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert "retry" not in step


@pytest.mark.parametrize(("label", "agent_pool", "dependencies"), NIGHTLY_BLOCKING_COLLECTIVE_JOBS)
def test_nightly_collective_owner_is_blocking(label: str, agent_pool: str, dependencies: str | list[str]) -> None:
    pipeline = yaml.safe_load(AMD_NIGHTLY_PIPELINE.read_text(encoding="utf-8"))
    matches = [step for step in _walk_steps(pipeline["steps"]) if step.get("label") == label]

    assert len(matches) == 1
    step = matches[0]
    assert step["agent_pool"] == agent_pool
    assert step["depends_on"] == "amd-build"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert step["timeout_in_minutes"] == 60
    assert step["source_file_dependencies"] == dependencies
    assert "retry" not in step


@pytest.mark.parametrize("label", NIGHTLY_BLOCKING_FULL_MODEL_LABELS)
def test_nightly_full_model_owner_is_blocking(label: str) -> None:
    pipeline = yaml.safe_load(AMD_NIGHTLY_PIPELINE.read_text(encoding="utf-8"))
    matches = [step for step in _walk_steps(pipeline["steps"]) if step.get("label") == label]

    assert len(matches) == 1
    step = matches[0]
    assert step["agent_pool"] == "mi300_1"
    assert step["depends_on"] == "amd-build"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert step["timeout_in_minutes"] == 120
    assert "retry" not in step


def test_qwen_image_has_one_amd_official_weight_nightly_owner() -> None:
    nightly = _steps_selecting_node(AMD_NIGHTLY_PIPELINE, QWEN_IMAGE_SMOKE_NODE)
    ready = _steps_selecting_node(AMD_READY_PIPELINE, QWEN_IMAGE_SMOKE_NODE)

    assert len(nightly) == 1
    assert nightly[0]["label"] == QWEN_IMAGE_SMOKE_LABEL
    assert ready == []


def test_qwen_image_21_docs_run_the_three_one_card_examples() -> None:
    step = _find_step("Qwen-Image 2.1 Text-to-Image Documentation", AMD_NIGHTLY_PIPELINE)
    assert step["grade"] == "Blocking"
    assert step["agent_pool"] == "mi300_1"
    assert step["source_file_dependencies"] == ["diffusion_text_to_image_doc", "rocm_diffusion_nightly_runner"]
    assert split(step["commands"][-1]) == [
        "bash",
        ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh",
        "1",
        "3",
        "75m",
        "rocm-qwen-image-21-docs",
        "tests/examples/offline_inference/test_text_to_image.py::test_text_to_image[more_cli_examples_001]",
        "tests/examples/online_serving/test_text_to_image.py::test_api_calls_001[omni_server0]",
        "tests/examples/online_serving/test_text_to_image.py::test_api_calls_002[omni_server0]",
        "-m",
        "full_model and example and rocm and MI325 and cards_1",
    ]


def test_qwen_image_merge_smoke_is_one_blocking_sdpa_job() -> None:
    """MERGE runs the default node with SDPA. Nightly keeps the AITER smoke."""
    step = _find_step("MERGE · Qwen-Image Online Smoke", AMD_MERGE_PIPELINE)
    command = "\n".join(step["commands"])

    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert step["timeout_in_minutes"] == 60
    assert step["artifact_paths"] == ["artifacts/rocm-qwen-image-merge/**/*"]
    assert "source_file_dependencies" not in step
    assert "export DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA" in step["commands"]
    assert "VLLM_ROCM_USE_AITER=1" not in command
    assert "AITER_JIT_DIR" not in command
    assert QWEN_IMAGE_SMOKE_NODE in command
    assert "slow and diffusion and rocm and MI325 and cards_1" in command
    assert "--run-level advanced_model" in command
    assert "full_model" not in command
    assert "Expected exactly one executed Qwen-Image MERGE test" in command
    assert "timeout --signal=TERM --kill-after=2m 45m" in command


QWEN_IMAGE_BATCH_NODE = "tests/e2e/online_serving/test_qwen_image.py::test_batch_001[default]"
_QWEN_IMAGE_BATCH_READY_MARKER = "slow and diffusion and rocm and MI325 and cards_1"
_QWEN_IMAGE_BATCH_MERGE_MARKER = "slow and diffusion and rocm and MI325 and cards_1"


def test_qwen_image_batch_is_core_on_ready_and_advanced_on_merge() -> None:
    """READY runs the batch node at core_model depth. MERGE runs it at advanced_model depth.

    Both jobs select the same ``slow`` mark. The single-request MERGE smoke stays.
    Nightly does not gain this node. Step and command timeouts are copied from that
    smoke, not measured here.
    """
    ready = _find_step("READY · Qwen-Image Batch", AMD_READY_PIPELINE)
    merge = _find_step("MERGE · Qwen-Image Batch", AMD_MERGE_PIPELINE)
    smoke = _find_step("MERGE · Qwen-Image Online Smoke", AMD_MERGE_PIPELINE)
    ready_command = "\n".join(ready["commands"])
    merge_command = "\n".join(merge["commands"])
    source = Path("tests/e2e/online_serving/test_qwen_image.py").read_text(encoding="utf-8")
    batch_head = source.split("def test_batch_001", 1)[0].rsplit("@pytest.mark.slow", 1)[1]

    for step, command, marker, artifact, message in (
        (
            ready,
            ready_command,
            _QWEN_IMAGE_BATCH_READY_MARKER,
            "artifacts/rocm-qwen-image-batch-ready/**/*",
            "Expected exactly one executed Qwen-Image READY batch test",
        ),
        (
            merge,
            merge_command,
            _QWEN_IMAGE_BATCH_MERGE_MARKER,
            "artifacts/rocm-qwen-image-batch-merge/**/*",
            "Expected exactly one executed Qwen-Image MERGE batch test",
        ),
    ):
        assert step["agent_pool"] == "mi300_1"
        assert step["mirror_hardwares"] == ["amdproduction"]
        assert step["depends_on"] == "amd-build"
        assert step["grade"] == "Blocking"
        assert step["timeout_in_minutes"] == 60
        assert "retry" not in step
        assert step["artifact_paths"] == [artifact]
        assert "source_file_dependencies" not in step
        assert "export DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA" in step["commands"]
        assert "VLLM_ROCM_USE_AITER=1" not in command
        assert "AITER_JIT_DIR" not in command
        assert command.count(QWEN_IMAGE_BATCH_NODE) == 2
        assert QWEN_IMAGE_SMOKE_NODE not in command
        assert _marker_expressions(step) == [marker, marker]
        assert "full_model" not in command
        assert message in command
        assert "timeout --signal=TERM --kill-after=2m 45m" in command

    assert "--run-level core_model" in ready_command
    assert "--run-level advanced_model" not in ready_command
    assert "--run-level advanced_model" in merge_command
    assert "--run-level core_model" not in merge_command
    assert "@pytest.mark.core_model" not in source
    assert "@pytest.mark.advanced_model" not in source
    assert "@pytest.mark.full_model" not in source
    assert QWEN_IMAGE_BATCH_NODE not in "\n".join(smoke["commands"])
    assert _steps_selecting_node(AMD_NIGHTLY_PIPELINE, QWEN_IMAGE_BATCH_NODE) == []
    assert "SINGLE_CARD_FEATURE_MARKS" in batch_head
    assert "DEFAULT_SMOKE_MARKS" not in batch_head
    single_card_line = source.split("SINGLE_CARD_FEATURE_MARKS = ", 1)[1].split("\n", 1)[0]
    assert '"rocm": "MI325"' in single_card_line
    parallel_line = source.split("PARALLEL_FEATURE_MARKS = ", 1)[1].split("\n", 1)[0]
    assert "rocm" not in parallel_line


def test_qwen_image_official_weight_nightly_smoke_is_blocking() -> None:
    step = _find_step(QWEN_IMAGE_SMOKE_LABEL, AMD_NIGHTLY_PIPELINE)

    assert step["agent_pool"].startswith("mi300_")
    card_count = step["agent_pool"].rsplit("_", 1)[1]
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert step["timeout_in_minutes"] >= 90
    assert "depends_on" not in step
    assert "retry" not in step
    assert len(step["artifact_paths"]) == 1
    assert step["artifact_paths"][0].startswith("artifacts/rocm-")
    assert step["artifact_paths"][0].endswith("/**/*")

    commands = step["commands"]
    all_commands = "\n".join(commands)
    env = step.get("env", {})
    assert env.get("VLLM_ROCM_USE_AITER") == "1" or ("export VLLM_ROCM_USE_AITER=1" in commands)
    assert env.get("DIFFUSION_ATTENTION_BACKEND") == "FLASH_ATTN" or (
        "export DIFFUSION_ATTENTION_BACKEND=FLASH_ATTN" in commands
    )
    assert "AITER_JIT_DIR" in all_commands
    assert "TORCH_EXTENSIONS_DIR" in all_commands
    assert "|| true" not in all_commands

    pytest_commands = [command for command in commands if "pytest" in split(command)]
    collect_commands = [command for command in pytest_commands if "--collect-only" in split(command)]
    run_commands = [command for command in pytest_commands if "--collect-only" not in split(command)]
    assert len(collect_commands) == 1
    assert len(run_commands) == 1

    collect_argv = split(collect_commands[0])
    run_argv = split(run_commands[0])
    collect_nodes = [arg for arg in collect_argv if arg.startswith("tests/") and "::" in arg]
    run_nodes = [arg for arg in run_argv if arg.startswith("tests/") and "::" in arg]
    assert len(collect_nodes) == 1
    assert run_nodes == collect_nodes

    expected_markers = f"slow and diffusion and rocm and MI325 and cards_{card_count}"
    assert collect_argv[collect_argv.index("-m") + 1] == expected_markers
    assert run_argv[run_argv.index("-m") + 1] == expected_markers
    assert collect_argv[collect_argv.index("--run-level") + 1] == "full_model"
    assert run_argv[run_argv.index("--run-level") + 1] == "full_model"
    assert "exit 5" in collect_commands[0]
    assert "index($$0, node)" in collect_commands[0]

    command_timeout = f"{step['timeout_in_minutes'] - 15}m"
    assert run_argv[:4] == [
        "timeout",
        "--signal=TERM",
        "--kill-after=2m",
        command_timeout,
    ]
    assert "--durations=0" in run_argv
    assert any(arg.startswith("--junitxml=") for arg in run_argv)
    assert "|" in run_argv
    assert "tee" in run_argv
    assert "record_cache_metadata" not in all_commands


def _leaf_steps(pipeline_path: Path) -> list[dict]:
    pipeline = _load_yaml(pipeline_path)
    return [step for entry in pipeline["steps"] for step in entry.get("steps", [entry])]


def _step_signature(step: dict) -> str:
    return yaml.safe_dump(step, sort_keys=True)


def _find_steps_selecting_path(pipeline_path: Path, test_path: str) -> list[dict]:
    pipeline = _load_yaml(pipeline_path)
    matches = []

    def walk(steps: list[dict]) -> None:
        for step in steps:
            if any(
                arg == test_path or arg.startswith(f"{test_path}::")
                for command in step.get("commands", [])
                for arg in split(command)
            ):
                matches.append(step)
            walk(step.get("steps", []))

    walk(pipeline.get("steps", []))
    return matches


def _find_model_executor_cpu_shard_step(pipeline_path: Path) -> dict:
    matches = []
    pipeline = _load_yaml(pipeline_path)

    def walk(steps: list[dict]) -> None:
        for step in steps:
            commands = step.get("commands", [])
            if any(
                split(command)[:7]
                == [
                    "python",
                    "-u",
                    ".buildkite/amd/scripts/run_cpu_suite.py",
                    "--timing-profile=.buildkite/amd/cpu-timings/model-executor-v1.json",
                    "model-executor",
                    "-sv",
                    "tests/model_executor",
                ]
                for command in commands
            ):
                matches.append(step)
            walk(step.get("steps", []))

    walk(pipeline.get("steps", []))
    assert len(matches) == 1, f"expected one model executor CPU shard step in {pipeline_path}"
    return matches[0]


def _find_diffusion_cpu_shard_step(pipeline_path: Path) -> dict:
    pipeline = _load_yaml(pipeline_path)
    matches = []

    def walk(steps: list[dict]) -> None:
        for step in steps:
            commands = step.get("commands", [])
            if any(
                "diffusion -sv tests/diffusion" in command
                and "--timing-profile=.buildkite/amd/cpu-timings/diffusion-v1.json" in command
                for command in commands
            ):
                matches.append(step)
            walk(step.get("steps", []))

    walk(pipeline.get("steps", []))
    assert len(matches) == 1, f"expected one diffusion CPU shard step in {pipeline_path}"
    return matches[0]


def test_ready_merge_composition_preserves_the_structural_union() -> None:
    ready_steps = _leaf_steps(AMD_READY_PIPELINE)
    merge_steps = _leaf_steps(AMD_MERGE_PIPELINE)
    ready_signatures = {_step_signature(step) for step in ready_steps}
    merge_signatures = {_step_signature(step) for step in merge_steps}

    shared = ready_signatures & merge_signatures
    ready_only = ready_signatures - merge_signatures
    merge_only = merge_signatures - ready_signatures
    assert shared
    assert ready_only
    assert merge_only

    combined = COMBINER.combine_test_suites(
        (
            f"READY_TESTS:{AMD_READY_PIPELINE}",
            f"MERGE_TESTS:{AMD_MERGE_PIPELINE}",
        )
    )
    assert [group["group"] for group in combined["steps"]] == [
        "READY_TESTS",
        "MERGE_TESTS",
    ]
    combined_ready_steps, combined_merge_steps = (group["steps"] for group in combined["steps"])
    combined_steps = combined_ready_steps + combined_merge_steps
    combined_signatures = [_step_signature(step) for step in combined_steps]

    assert {_step_signature(step) for step in combined_ready_steps} == ready_signatures
    assert {_step_signature(step) for step in combined_merge_steps} == merge_only
    assert len(combined_signatures) == len(set(combined_signatures))
    assert set(combined_signatures) == ready_signatures | merge_signatures
    assert sum(step.get("parallelism", 1) for step in combined_steps) < sum(
        step.get("parallelism", 1) for step in ready_steps + merge_steps
    )


@pytest.mark.parametrize("extra_pipeline", [AMD_NIGHTLY_PIPELINE, AMD_WEEKLY_PIPELINE], ids=["nightly", "weekly"])
def test_combined_extra_tier_preserves_every_distinct_step(extra_pipeline: Path) -> None:
    pipelines = [AMD_READY_PIPELINE, AMD_MERGE_PIPELINE, extra_pipeline]
    extra_group = "NIGHTLY_TESTS" if extra_pipeline == AMD_NIGHTLY_PIPELINE else "WEEKLY_TESTS"
    groups = ["READY_TESTS", "MERGE_TESTS", extra_group]
    raw_signatures = {_step_signature(step) for path in pipelines for step in _leaf_steps(path)}

    combined = COMBINER.combine_test_suites(tuple(f"{group}:{path}" for group, path in zip(groups, pipelines)))
    combined_signatures = [_step_signature(step) for group in combined["steps"] for step in group["steps"]]

    assert len(combined_signatures) == len(set(combined_signatures))
    assert set(combined_signatures) == raw_signatures


def test_omni_processor_full_matrix_moves_to_nightly_with_blocking_rocm_smoke() -> None:
    smoke_definitions = []
    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        pipeline = _load_yaml(pipeline_path)
        steps = list(_walk_steps(pipeline["steps"]))

        assert all(step.get("label") != OMNI_PROCESSOR_FULL_LABEL for step in steps)
        assert all(step.get("env", {}).get(OMNI_PROCESSOR_TIMING_ENV) != "1" for step in steps)

        smoke = _find_step(OMNI_PROCESSOR_SMOKE_LABEL, pipeline_path)
        smoke_definitions.append(smoke)
        assert smoke["agent_pool"] == "mi300_1"
        assert smoke["depends_on"] == "amd-build"
        assert smoke["mirror_hardwares"] == ["amdproduction"]
        assert smoke["grade"] == "Blocking"
        assert smoke["timeout_in_minutes"] == 10
        assert smoke["commands"][0] == "export VLLM_ROCM_USE_AITER=0"

        argv = split(smoke["commands"][1])
        assert argv[:4] == ["timeout", "--signal=TERM", "--kill-after=1m", "8m"]
        assert f"{OMNI_PROCESSOR_TEST}::test_rocm_processor_snapshot_smoke" in argv
        assert argv[argv.index("-m") + 1] == "core_model and cpu and omni"
        assert "--durations=0" in argv
        assert "-k" not in argv

        model_executor_step = next(
            step for step in steps if step.get("label", "").startswith("Simple · Model Executor Test")
        )
        pytest_command = next(
            command for command in model_executor_step["commands"] if "tests/model_executor" in command
        )
        assert "core_model and cpu and not omni" in pytest_command

    assert smoke_definitions[0] == smoke_definitions[1]

    nightly = _load_yaml(AMD_NIGHTLY_PIPELINE)
    nightly_steps = list(_walk_steps(nightly["steps"]))
    lane_definitions = [step for step in nightly_steps if step.get("label") == OMNI_PROCESSOR_FULL_LABEL]
    assert len(lane_definitions) == 1

    step = lane_definitions[0]
    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert step["timeout_in_minutes"] == 60
    assert step["env"] == {OMNI_PROCESSOR_TIMING_ENV: "1"}
    assert step["artifact_paths"] == ["artifacts/omni-processor/**/*"]
    assert step["commands"][0] == "export VLLM_ROCM_USE_AITER=0"
    assert step["commands"][1].startswith("bash .buildkite/amd/scripts/run-omni-processor-test.sh\n")
    assert "Expected exactly 24 executed Omni Processor tests" in step["commands"][1]
    assert [
        candidate["label"]
        for candidate in nightly_steps
        if candidate.get("env", {}).get(OMNI_PROCESSOR_TIMING_ENV) == "1"
    ] == [OMNI_PROCESSOR_FULL_LABEL]

    runner = AMD_OMNI_PROCESSOR_RUNNER.read_text(encoding="utf-8")
    assert runner.count("\npytest -s -v \\\n") == 1
    assert OMNI_PROCESSOR_TEST in runner
    assert "-m 'core_model and cpu and omni'" in runner
    assert "--durations=0" in runner
    assert '--junitxml="${artifact_root}/pytest.xml"' in runner
    assert 'tee "${artifact_root}/pytest.log"' in runner
    assert "record_cpu_context before" in runner
    assert "record_cpu_context after" in runner
    assert "pytest_status=${pipeline_status[0]}" in runner
    assert "tee_status=${pipeline_status[1]}" in runner
    assert 'exit "${pytest_status}"' in runner


@pytest.mark.parametrize(
    "pipeline_path",
    [AMD_READY_PIPELINE, AMD_MERGE_PIPELINE],
    ids=["ready", "merge"],
)
def test_model_executor_cpu_shards_keep_fast_personaplex_and_exclude_slow_stress(
    pipeline_path: Path,
) -> None:
    step = _find_model_executor_cpu_shard_step(pipeline_path)
    pytest_command = next(command for command in step["commands"] if "tests/model_executor" in command)
    argv = split(pytest_command)

    assert step["parallelism"] == 5
    assert argv[:7] == [
        "python",
        "-u",
        ".buildkite/amd/scripts/run_cpu_suite.py",
        "--timing-profile=.buildkite/amd/cpu-timings/model-executor-v1.json",
        "model-executor",
        "-sv",
        "tests/model_executor",
    ]
    assert step["artifact_paths"] == ["artifacts/amd-cpu-suites/**/*"]
    assert "--basetemp=$${TMPDIR:?}/p" in argv
    assert argv[argv.index("-m") + 1] == MODEL_EXECUTOR_CPU_MARKERS
    assert all(not arg.startswith("--ignore") for arg in argv)
    assert [arg.removeprefix("--deselect=") for arg in argv if arg.startswith("--deselect=")] == (
        PERSONAPLEX_TEMPORAL_STRESS_NODES
    )
    assert not any(arg.startswith(("--num-shards", "--shard-id")) for arg in argv)
    assert "-k" not in argv


def test_personaplex_temporal_stress_has_one_blocking_nightly_owner() -> None:
    steps = _find_steps_selecting_path(
        AMD_NIGHTLY_PIPELINE,
        PERSONAPLEX_TEMPORAL_PATH,
    )
    assert len(steps) == 1
    step = steps[0]

    assert step["label"] == PERSONAPLEX_TEMPORAL_LABEL
    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert step["timeout_in_minutes"] == 120
    assert step["artifact_paths"] == [PERSONAPLEX_TEMPORAL_ARTIFACTS]
    assert "depends_on" not in step
    assert "retry" not in step

    commands = step["commands"]
    all_commands = "\n".join(commands)
    pytest_commands = [command for command in commands if "pytest" in split(command)]
    collect_commands = [command for command in pytest_commands if "--collect-only" in split(command)]
    run_commands = [command for command in pytest_commands if "--collect-only" not in split(command)]
    assert len(collect_commands) == 1
    assert len(run_commands) == 1

    collect_argv = split(collect_commands[0])
    assert collect_argv[:3] == [
        "pytest",
        "--collect-only",
        "-q",
    ]
    assert collect_argv[3:4] == PERSONAPLEX_TEMPORAL_STRESS_NODES
    assert "$$PERSONAPLEX_TEMPORAL_ARTIFACT_DIR/collection.txt" in collect_commands[0]

    run_argv = split(run_commands[0])
    assert run_argv[:5] == [
        "timeout",
        "--signal=TERM",
        "--kill-after=2m",
        "110m",
        "pytest",
    ]
    assert run_argv[5:8] == [
        "-s",
        "-v",
        "-ra",
    ]
    assert run_argv[8:9] == PERSONAPLEX_TEMPORAL_STRESS_NODES
    assert "--durations=50" in run_argv
    assert "--junitxml=$$PERSONAPLEX_TEMPORAL_ARTIFACT_DIR/pytest.xml" in run_argv
    assert "$$PERSONAPLEX_TEMPORAL_ARTIFACT_DIR/pytest.log" in run_commands[0]
    assert "-n" not in run_argv
    assert "-k" not in run_argv
    assert all(not arg.startswith("--ignore") for arg in run_argv)
    assert "|| true" not in all_commands
    assert "VLLM_CI_ALLOW_NO_TESTS" not in all_commands
    assert "$$PERSONAPLEX_TEMPORAL_ARTIFACT_DIR/pytest-summary.txt" in all_commands


_NIGHTLY_UNITS_PROMOTIONS = (
    (
        "Simple · Omni Processor Test",
        24,
        "Omni Processor",
        "UNUSED_ARTIFACT_DIR",
        "bash .buildkite/amd/scripts/run-omni-processor-test.sh",
    ),
    ("Simple · Pi0.5 CPU Test", 104, "Pi0.5 CPU", "PI05_CPU_ARTIFACT_DIR", "pytest -sv"),
    (
        "Simple · PersonaPlex Temporal Streaming Test",
        3,
        "PersonaPlex temporal streaming",
        "PERSONAPLEX_TEMPORAL_ARTIFACT_DIR",
        "pytest -s -v",
    ),
)


@pytest.mark.parametrize("label,count,name,artifact_env,command_fragment", _NIGHTLY_UNITS_PROMOTIONS)
@pytest.mark.parametrize(
    "scenario", ["pass", "skipped", "wrong-count", "zero-tests", "failure", "error", "pytest-failure", "timeout"]
)
def test_nightly_units_promotion_execution_guard(
    tmp_path: Path, label: str, count: int, name: str, artifact_env: str, command_fragment: str, scenario: str
) -> None:
    assert _find_step(label, AMD_NIGHTLY_PIPELINE)["grade"] == "Blocking"
    # The CPU processor and Pi0.5 jobs have a step timeout, not an inner timeout command.
    pytest_status = 1 if scenario == "pytest-failure" else 124 if scenario == "timeout" else 0
    timeout_status = 124 if scenario == "timeout" else None
    tests = 0 if scenario == "zero-tests" else count + int(scenario == "wrong-count")
    expected_message = f"Expected exactly {count} executed {name} tests"
    extra_env = {"BUILDKITE_BUILD_CHECKOUT_PATH": str(tmp_path)}
    if label == "Simple · Pi0.5 CPU Test":
        expected_message = "Expected every collected Pi0.5 CPU test to run and pass"
        extra_env["PI05_CPU_COLLECTED"] = str(count)
    _assert_nightly_junit_guard(
        tmp_path,
        step_label=label,
        command_fragment=command_fragment,
        expected_message=expected_message,
        artifact_env=artifact_env,
        job_id_prefix="nightly-units-guard",
        pytest_status=pytest_status,
        tests=tests,
        skipped=int(scenario == "skipped"),
        failures=int(scenario == "failure"),
        errors=int(scenario == "error"),
        timeout_status=timeout_status,
        expected_status={"pass": 0, "pytest-failure": 1, "timeout": 124}.get(scenario, 5),
        extra_env=extra_env,
    )


def test_rocm_fp8_v4_long_selection() -> None:
    step = _find_step("ROCm FP8 - AITER MHA v4 long context", AMD_NIGHTLY_PIPELINE)
    assert (step["agent_pool"], step["grade"]) == ("mi300_1", "NonBlocking")
    assert step["env"]["VLLM_ROCM_USE_AITER"] == "1"
    dependencies = _load_yaml(AMD_SOURCE_DEPENDENCIES)["source_file_dependencies"]
    assert "rocm_fp8_long_context" in step["source_file_dependencies"]
    assert "tests/diffusion/rocm_fp8/test_aiter_mha_v4_fp8_long.py" in dependencies["rocm_fp8_long_context"]
    assert step["env"]["ROCM_DIFFUSION_RUN_LEVEL"] == "full_model"
    assert split(step["commands"][-1]) == [
        "bash",
        ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh",
        "1",
        "2",
        "30m",
        "rocm-fp8-v4-long",
        "tests/diffusion/rocm_fp8/test_aiter_mha_v4_fp8_long.py",
        "-m",
        "full_model and diffusion and rocm and MI325 and cards_1",
    ]
    assert step["artifact_paths"] == ["artifacts/rocm-fp8-v4-long/**/*"]


def test_pi05_nightly_collection_guard_uses_the_runtime_selector_and_fails_closed(tmp_path: Path) -> None:
    step = _find_step("Simple · Pi0.5 CPU Test", AMD_NIGHTLY_PIPELINE)
    collect_command = next(command for command in step["commands"] if "--collect-only" in command)
    run_command = next(command for command in step["commands"] if "pytest -sv" in command)
    selector = "tests/diffusion/models/pi05/test_pi05_units.py -m 'core_model and cpu'"

    assert selector in collect_command
    assert selector in run_command
    assert "grep -c '::' || true" in collect_command

    _assert_nightly_junit_guard(
        tmp_path,
        step_label="Simple · Pi0.5 CPU Test",
        command_fragment="pytest -sv",
        expected_message="Expected every collected Pi0.5 CPU test to run and pass",
        artifact_env="PI05_CPU_ARTIFACT_DIR",
        job_id_prefix="nightly-units-zero-collection",
        pytest_status=0,
        tests=104,
        skipped=0,
        failures=0,
        errors=0,
        timeout_status=None,
        expected_status=5,
        extra_env={
            "BUILDKITE_BUILD_CHECKOUT_PATH": str(tmp_path),
            "PI05_CPU_COLLECTED": "0",
        },
    )


def test_rocm_fp8_d256_long_selection() -> None:
    step = _find_step("ROCm FP8 - D256 long context", AMD_NIGHTLY_PIPELINE)
    assert (step["agent_pool"], step["grade"]) == ("mi300_1", "NonBlocking")
    assert step["env"]["VLLM_ROCM_USE_AITER"] == "1"
    dependencies = _load_yaml(AMD_SOURCE_DEPENDENCIES)["source_file_dependencies"]
    assert "rocm_fp8_d256_long" in step["source_file_dependencies"]
    assert "tests/diffusion/rocm_fp8/test_flash_attn_fp8_hip_long.py" in dependencies["rocm_fp8_d256_long"]
    assert step["env"]["ROCM_DIFFUSION_RUN_LEVEL"] == "full_model"
    assert split(step["commands"][-1]) == [
        "bash",
        ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh",
        "1",
        "3",
        "30m",
        "rocm-fp8-d256-long",
        "tests/diffusion/rocm_fp8/test_flash_attn_fp8_hip_long.py",
        "-m",
        "full_model and diffusion and rocm and MI325 and cards_1",
    ]
    assert step["artifact_paths"] == ["artifacts/rocm-fp8-d256-long/**/*"]


def test_ar_paged_attention_gpu_lane_is_blocking_and_pinned() -> None:
    lane_definitions = []
    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        group = _find_group(DIFFUSION_GROUP, pipeline_path)
        step = next((item for item in group["steps"] if item.get("label") == AR_PAGED_ATTENTION_LABEL), None)
        assert step is not None, f"missing {AR_PAGED_ATTENTION_LABEL} from {DIFFUSION_GROUP} in {pipeline_path}"
        lane_definitions.append(step)

        assert step["grade"] == "Blocking"
        assert step["timeout_in_minutes"] == 25
        assert "export VLLM_OMNI_AR_FA_REQUIRED=1" in step["commands"]

        pytest_commands = [command for command in step["commands"] if "pytest" in command]
        assert len(pytest_commands) == 2

        argv = split(pytest_commands[0])
        assert argv[:4] == ["timeout", "--signal=TERM", "--kill-after=2m", "15m"]
        assert "tests/diffusion/ar_diffusion/test_paged_attention.py" in argv
        assert argv[argv.index("-m") + 1] == AR_PAGED_ATTENTION_MARKERS
        assert argv[argv.index("--run-level") + 1] == "core_model"

        transfer_argv = split(pytest_commands[1])
        assert transfer_argv[:4] == ["timeout", "--signal=TERM", "--kill-after=1m", "5m"]
        assert "tests/diffusion/utils/test_chunked_transfer.py" in transfer_argv
        assert transfer_argv[transfer_argv.index("-m") + 1] == AR_PAGED_ATTENTION_MARKERS
        assert transfer_argv[transfer_argv.index("--run-level") + 1] == "core_model"

    assert lane_definitions[0] == lane_definitions[1]


# These jobs previously selected CUDA-marked items on AMD. Each migrated lane
# now selects its qualified ROCm variants and verifies the exact collection
# before running the GPU workload.
_ROCM_MIGRATED_AMD_GPU_JOBS = (
    (
        "Diffusion · Model Test",
        AMD_READY_PIPELINE,
        "Blocking",
        274,
        "core_model and rocm and MI325 and not nvidia_only and not "
        "(cards_2 or cards_3 or cards_4 or cards_5 or cards_6 or cards_7 or cards_8)",
    ),
    (
        "ROCm · Model Executor GPU Coverage (R2-01) · Shard %N/%t",
        AMD_READY_PIPELINE,
        "Blocking",
        R2_01_EXPECTED_COUNT,
        "core_model and rocm and MI325 and not nvidia_only and not "
        "(cards_2 or cards_3 or cards_4 or cards_5 or cards_6 or cards_7 or cards_8)",
    ),
    (
        "ROCm · Entrypoints GPU Coverage (R2-02)",
        AMD_READY_PIPELINE,
        "Blocking",
        5,
        "core_model and rocm and MI325 and not nvidia_only and not "
        "(cards_2 or cards_3 or cards_4 or cards_5 or cards_6 or cards_7 or cards_8)",
    ),
    (
        "Diffusion · LoRA Test",
        AMD_MERGE_PIPELINE,
        "Blocking",
        1,
        "advanced_model and rocm and MI325 and cards_1 and not nvidia_only",
    ),
    (
        "Diffusion · Wan22 Offline Test",
        AMD_MERGE_PIPELINE,
        "Blocking",
        2,
        "advanced_model and rocm and MI325 and cards_1 and diffusion and not nvidia_only",
    ),
    (
        "Diffusion · Wan22 Online Test",
        AMD_MERGE_PIPELINE,
        "Blocking",
        1,
        "advanced_model and rocm and MI325 and cards_1 and diffusion and not nvidia_only",
    ),
    (
        "Omni Model Test Qwen3-Omni",
        AMD_MERGE_PIPELINE,
        "Blocking",
        10,
        "advanced_model and rocm and MI325 and not nvidia_only",
    ),
    (
        "Qwen3-Omni SHM Leak Test",
        AMD_MERGE_PIPELINE,
        "Blocking",
        1,
        "advanced_model and rocm and MI325 and cards_2 and not nvidia_only",
    ),
    (
        "Qwen3-TTS Base E2E Test",
        AMD_MERGE_PIPELINE,
        "Blocking",
        3,
        "advanced_model and rocm and MI325 and cards_1 and not nvidia_only",
    ),
)

# Migrated jobs retain exactly one guard for their original collection. This
# job also owns a separately guarded blocking parity suite.
_ROCM_MIGRATED_AMD_GPU_EXTRA_COLLECTION_GUARDS = {
    "Qwen3-TTS Base E2E Test": 1,
}


def test_ready_and_merge_pipelines_have_no_cuda_marker_selectors() -> None:
    assert _amd_marker_selector_inventory("cuda") == set()


def test_migrated_amd_gpu_jobs_select_exact_rocm_collections() -> None:
    for label, pipeline_path, grade, expected_count, marker_expression in _ROCM_MIGRATED_AMD_GPU_JOBS:
        step = _find_step(label, pipeline_path)
        assert step.get("grade") == grade

        all_collect_commands = [command for command in step["commands"] if AMD_COLLECTION_GUARD.name in command]
        assert len(all_collect_commands) == 1 + _ROCM_MIGRATED_AMD_GPU_EXTRA_COLLECTION_GUARDS.get(label, 0)
        collect_commands = [
            command
            for command in all_collect_commands
            if marker_expression in _marker_expressions({"commands": [command]})
        ]
        run_commands = [
            command
            for command in step["commands"]
            if AMD_COLLECTION_GUARD.name not in command
            and marker_expression in _marker_expressions({"commands": [command]})
        ]
        assert len(collect_commands) == 1
        assert len(run_commands) == 1
        assert _marker_expressions({"commands": collect_commands}) == [marker_expression]
        assert _marker_expressions({"commands": run_commands}) == [marker_expression]

        collect_argv = split(collect_commands[0])
        bash_at = collect_argv.index("bash")
        assert collect_argv[bash_at : bash_at + 2] == ["bash", str(AMD_COLLECTION_GUARD)]
        assert collect_argv[bash_at + 2] == str(expected_count)
        if "Shard %N/%t" in label:
            assert '$${BUILDKITE_PARALLEL_JOB:-0}" == "0"' in collect_commands[0]


def test_rocm_fp8_dispatch_selection() -> None:
    step = _find_step("ROCm FP8 - FlashAttention dispatch", AMD_READY_PIPELINE)
    assert (step["agent_pool"], step["grade"]) == ("mi300_1", "NonBlocking")
    assert step["env"]["VLLM_ROCM_USE_AITER"] == "1"
    assert step["env"]["ROCM_DIFFUSION_RUN_LEVEL"] == "core_model"
    assert split(step["commands"][-1]) == [
        "bash",
        ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh",
        "1",
        "88",
        "30m",
        "rocm-fp8-dispatch",
        "tests/diffusion/rocm_fp8/test_flash_attn_fp8_hip.py",
        "tests/diffusion/rocm_fp8/test_flash_attn_fp8_rotation.py",
        "-m",
        "core_model and diffusion and rocm and MI325 and cards_1",
    ]
    assert step["artifact_paths"] == ["artifacts/rocm-fp8-dispatch/**/*"]


def test_diffusion_model_ready_excludes_platform_only_collection() -> None:
    step = _find_step("Diffusion · Model Test", AMD_READY_PIPELINE)
    platform_only_paths = (
        "tests/diffusion/models/magi2/test_npu_attention.py",
        "tests/diffusion/models/magi2/test_npu_layers.py",
        "tests/diffusion/models/magi2/test_npu_moe.py",
    )
    model_commands = [
        command
        for command in step["commands"]
        if "tests/diffusion/models/" in command and "core_model and rocm and MI325" in command
    ]
    assert len(model_commands) == 2
    for command in model_commands:
        for path in platform_only_paths:
            assert f"--ignore={path}" in command

    source = Path("tests/diffusion/models/sensenova_u1/test_sensenova_u1_paged_decode.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    flash_attention_tests = (
        "test_paged_attention_matches_sdpa_over_the_same_buffer",
        "test_a_captured_graph_follows_a_later_length",
        "test_a_captured_graph_writes_each_step_to_its_own_slot",
        "test_a_whole_decode_loop_matches_the_unpaged_path",
    )
    for name in flash_attention_tests:
        decorators = functions[name].decorator_list
        assert "pytest.mark.nvidia_only" in {ast.unparse(decorator) for decorator in decorators}
        hardware_mark = next(
            decorator
            for decorator in decorators
            if isinstance(decorator, ast.Call)
            and isinstance(decorator.func, ast.Name)
            and decorator.func.id == "hardware_test"
        )
        resources = next(keyword.value for keyword in hardware_mark.keywords if keyword.arg == "res")
        assert isinstance(resources, ast.Dict)
        resource_keys = [key for key in resources.keys if key is not None]
        assert len(resource_keys) == len(resources.keys)
        assert [ast.literal_eval(key) for key in resource_keys] == ["cuda"]
        assert [ast.literal_eval(value) for value in resources.values] == ["L4"]


def test_amd_collection_guard_rejects_empty_and_changed_collections() -> None:
    guard = AMD_COLLECTION_GUARD.read_text(encoding="utf-8")
    assert "set -euo pipefail" in guard
    assert 'pytest --collect-only -q "$@"' in guard
    assert "^tests\\/.*::" in guard
    assert '"${actual_count}" != "${expected_count}"' in guard


_R2_02_LABEL = "ROCm · Entrypoints GPU Coverage (R2-02)"
_R2_02_JUNIT_MESSAGE = "Expected exactly 5 executed entrypoint GPU tests"


def test_r2_02_entrypoint_execution_guard_is_blocking() -> None:
    """The blocking job requires five executed tests and clean teardown."""
    step = _find_step(_R2_02_LABEL, AMD_READY_PIPELINE)
    commands = step["commands"]
    joined = "\n".join(commands)

    assert step["grade"] == "Blocking"
    assert step["agent_pool"] == "mi300_1"
    assert step["timeout_in_minutes"] == 30
    assert step["artifact_paths"] == ["artifacts/rocm-r2-02/**/*"]
    assert "assert-pytest-collection.sh 5" in joined
    assert _R2_02_JUNIT_MESSAGE in joined
    assert "PIPESTATUS[0]" in joined
    assert '(exit "$$status")' in joined
    assert "check_process_cleanup.py check" in joined
    assert "set -o pipefail" in joined
    pytest_index = next(i for i, command in enumerate(commands) if _R2_02_JUNIT_MESSAGE in command)
    cleanup_index = next(i for i, command in enumerate(commands) if "check_process_cleanup.py check" in command)
    assert pytest_index < cleanup_index


@pytest.mark.parametrize(
    ("second_ps", "expected_status"),
    [("same", 0), ("leak", 1), ("ps", 0), ("clock-shift", 0)],
    ids=("clean", "leaked-process", "ignored-ps", "wall-clock-correction"),
)
def test_r2_02_entrypoint_cleanup_failure_propagates(
    tmp_path: Path,
    second_ps: str,
    expected_status: int,
) -> None:
    step = _find_step(_R2_02_LABEL, AMD_READY_PIPELINE)
    before = next(command for command in step["commands"] if "processes-before.txt" in command)
    cleanup = next(command for command in step["commands"] if "check_process_cleanup.py check" in command)
    commands = "\n".join((before, cleanup)).replace("$$", "$")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    count_file = tmp_path / "ps-count"
    proc = tmp_path / "proc/10"
    proc.mkdir(parents=True)
    proc.joinpath("stat").write_text("10 (python) S 1 " + "0 " * 17 + "1000", encoding="utf-8")
    leak_stat = "99 (leaked) S 1 " + "0 " * 17 + "2000"

    def write_executable(name: str, body: str) -> None:
        path = fake_bin / name
        path.write_text(f"#!/bin/bash\nset -euo pipefail\n{body}", encoding="utf-8")
        path.chmod(0o755)

    write_executable("rocminfo", "exit 0\n")
    write_executable("sleep", "exit 0\n")
    write_executable(
        "python3",
        'if [[ "${1:-}" == "-" ]]; then cat >/dev/null; exit 0; fi\n'
        'if [[ "${1:-}" == *check_process_cleanup.py && "${2:-}" == snapshot ]]; then\n'
        '  exec "$REAL_PYTHON" "$@" --proc-root "$PROC_ROOT"; fi\n'
        'exec "$REAL_PYTHON" "$@"\n',
    )
    write_executable(
        "ps",
        "n=0\n"
        'if [[ -f "$PS_COUNT_FILE" ]]; then n=$(cat "$PS_COUNT_FILE"); fi\n'
        'printf "%s\\n" "$((n + 1))" > "$PS_COUNT_FILE"\n'
        'start="10:00:00"; if [[ "$n" != 0 && "$PS_SECOND" == clock-shift ]]; then start="09:59:59"; fi\n'
        'printf "%s\\n" "10 1 Mon Nov 2 $start 2026 S python"\n'
        'if [[ "$n" == "0" ]]; then exit 0; fi\n'
        'case "$PS_SECOND" in\n'
        '  leak) mkdir -p "$PROC_ROOT/99"\n'
        f'    printf "%s\\n" "{leak_stat}" > "$PROC_ROOT/99/stat" ;;\n'
        '  ps) printf "%s\\n" "99 1 Mon Nov 2 00:00:01 2026 S ps" ;;\n'
        "esac\n"
        "exit 0\n",
    )
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{fake_bin}{os.pathsep}{env['PATH']}",
            "VLLM_CI_DOCKER_DISABLED": "1",
            "VLLM_CI_REQUIRE_PERSISTENT_HF_CACHE": "0",
            "BUILDKITE_JOB_ID": f"r2-02-cleanup-{tmp_path.name}",
            "HF_HOME": str(tmp_path / "hf"),
            "R2_02_ARTIFACT_DIR": str(artifact_dir),
            "PS_COUNT_FILE": str(count_file),
            "PROC_ROOT": str(tmp_path / "proc"),
            "REAL_PYTHON": sys.executable,
            "PS_SECOND": second_ps,
            "TEST_COMMANDS": commands,
        }
    )
    result = subprocess.run(
        ["bash", str(AMD_RUNNER)],
        cwd=Path.cwd(),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == expected_status, result.stdout + result.stderr
    cleanup_log = (artifact_dir / "process-cleanup.txt").read_text(encoding="utf-8")
    if expected_status == 0:
        assert "status=PASS leaked_processes=0" in cleanup_log
    else:
        assert "leaked_processes_detected=1" in cleanup_log


@pytest.mark.parametrize(("label", "agent_pool", "expected_count", "markers", "artifacts"), TINY_DIFFUSION_JOBS)
def test_tiny_diffusion_multigpu_nightly_uses_native_rocm_collection(
    label: str,
    agent_pool: str,
    expected_count: int,
    markers: str,
    artifacts: str,
) -> None:
    step = _find_step(label, AMD_NIGHTLY_PIPELINE)

    assert step["agent_pool"] == agent_pool
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert step["timeout_in_minutes"] == 50
    assert step["artifact_paths"] == [artifacts]
    assert "retry" not in step
    assert step["env"]["ROCM_DIFFUSION_RUN_LEVEL"] == "core_model"
    assert len(step["commands"]) == 1
    if agent_pool == "mi300_2":
        nodes = [TINY_DIFFUSION_PATH]
    else:
        cases = TINY_DIFFUSION_STABLE_4GPU_CASES if expected_count == 9 else TINY_DIFFUSION_STARTUP_4GPU_CASES
        nodes = [f"{TINY_DIFFUSION_PATH}::{case}" for case in cases]
        assert len(nodes) == expected_count
        assert set(TINY_DIFFUSION_STABLE_4GPU_CASES).isdisjoint(TINY_DIFFUSION_STARTUP_4GPU_CASES)
    assert split(step["commands"][0]) == [
        "bash",
        ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh",
        agent_pool.rsplit("_", 1)[1],
        str(expected_count),
        "40m",
        artifacts.split("/")[1],
        *nodes,
        "-m",
        markers,
    ]
    for cuda_marker in ("cuda", "L4", "H100", "B200"):
        assert re.search(rf"\b{cuda_marker}\b", markers) is None


def test_flux2_klein_tiny_diffusion_has_cold_start_headroom() -> None:
    """The distributed Flux2Klein cold start must not retain the 600s default."""
    settings_source = Path("tests/model_tests/diffusion/model_settings.py").read_text(encoding="utf-8")
    flux2_settings = settings_source.split('"Flux2KleinPipeline":', 1)[1].split('"LTX2Pipeline":', 1)[0]
    config_source = Path("tests/model_tests/diffusion/config_types.py").read_text(encoding="utf-8")
    offline_source = Path("tests/model_tests/diffusion/test_common_offline.py").read_text(encoding="utf-8")

    assert "offline_init_timeout_s: int | None = None" in config_source
    assert "offline_init_timeout_s=900" in flux2_settings
    assert "if settings.offline_init_timeout_s is not None:" in offline_source
    assert 'model_kwargs["init_timeout"] = settings.offline_init_timeout_s' in offline_source


def test_longcat_image_edit_tiny_diffusion_has_cold_start_headroom() -> None:
    """The LongCat Image Edit cold start must not retain the 600s default."""
    settings_source = Path("tests/model_tests/diffusion/model_settings.py").read_text(encoding="utf-8")
    longcat_edit_settings = settings_source.split('"LongCatImageEditPipeline":', 1)[1].split('"FluxPipeline":', 1)[0]

    assert "offline_init_timeout_s=900" in longcat_edit_settings


def test_rocm_fp8_v4_rotation_selection() -> None:
    step = _find_step("ROCm FP8 - AITER QK rotation", AMD_READY_PIPELINE)
    assert (step["agent_pool"], step["grade"]) == ("mi300_1", "Blocking")
    assert step["env"]["VLLM_ROCM_USE_AITER"] == "1"
    assert step["env"]["ROCM_DIFFUSION_RUN_LEVEL"] == "core_model"
    assert split(step["commands"][-1]) == [
        "bash",
        ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh",
        "1",
        "3",
        "30m",
        "rocm-fp8-v4-rotation",
        "tests/diffusion/rocm_fp8/test_aiter_mha_v4_fp8_rotation.py",
        "-m",
        "core_model and diffusion and rocm and MI325 and cards_1",
    ]
    assert step["artifact_paths"] == ["artifacts/rocm-fp8-v4-rotation/**/*"]


def test_wan_sdpa_alignment_cpu_case_stays_shared_and_cuda_kernel_stays_nvidia() -> None:
    cpu_case = Path("tests/diffusion/distributed/test_wan_attention_sdpa_alignment.py").read_text(encoding="utf-8")
    cuda_case = Path("tests/diffusion/distributed/test_wan_attention_sdpa_alignment_cuda.py").read_text(
        encoding="utf-8"
    )
    assert "pytest.mark.cpu" in cpu_case
    assert "rocm" not in cpu_case
    # Only the channels-last alignment case runs on MI325; ROCm memory-efficient
    # SDPA has no kernel for the real Wan head, so that case is nvidia_only.
    assert 'res={"cuda": "L4"}' in cuda_case
    assert cuda_case.count('"rocm": "MI325"') == 1
    rocm_mark = cuda_case.index('"rocm": "MI325"')
    assert cuda_case.index("def test_alignment_keeps_channels_last_spatial_local_queries") > rocm_mark
    real_kernel = cuda_case.index("def test_real_wan_attention_memory_efficient_sdpa")
    assert real_kernel < rocm_mark
    assert cuda_case.rindex("@pytest.mark.nvidia_only", 0, real_kernel) > cuda_case.rindex("\n\n\n", 0, real_kernel)


@pytest.mark.parametrize("label", ["Diffusion · Batch Test", "Diffusion · Offloader Test", "Diffusion · Cache Test"])
def test_ready_diffusion_gpu_lanes_select_rocm_variants(label: str) -> None:
    step = _find_step(label, AMD_READY_PIPELINE)
    pytest_command = next(command for command in step["commands"] if "pytest" in command)
    argv = split(pytest_command)

    assert argv[argv.index("-m") + 1] == "core_model and rocm and MI325 and cards_1"


@pytest.mark.parametrize(
    ("label", "pipeline", "cards"),
    [
        ("ROCm · Ulysses UAA Attention · 2-GPU", AMD_READY_PIPELINE, "cards_2"),
        ("ROCm · Ulysses UAA Attention · 4-GPU", AMD_MERGE_PIPELINE, "cards_4"),
    ],
)
def test_amd_ulysses_lanes_cover_uaa_and_attention_sp(label: str, pipeline: Path, cards: str) -> None:
    step = _find_step(label, pipeline)
    pytest_commands = [command for command in step["commands"] if "pytest" in command]

    assert step["grade"] == "Blocking"
    assert len(pytest_commands) == 1
    assert "tests/diffusion/attention/test_ulysses_uaa.py" in pytest_commands[0]
    assert "tests/diffusion/attention/test_attention_sp.py" in pytest_commands[0]
    assert all(f"core_model and rocm and MI325 and {cards}" in command for command in pytest_commands)

    argv = split(pytest_commands[0])
    assert argv[:4] == ["timeout", "--signal=TERM", "--kill-after=2m", "20m"]
    assert step["timeout_in_minutes"] == 25
    assert "--durations=20" in argv


def test_qwen3_tts_base_preserves_advanced_model_arguments() -> None:
    step = _find_step("Qwen3-TTS Base E2E Test")
    commands = step["commands"]

    assert all("bash -c" not in command for command in commands)
    pytest_command = next(command for command in commands if "pytest" in split(command))
    argv = split(pytest_command)

    marker_index = argv.index("-m")
    run_level_index = argv.index("--run-level")
    assert argv[marker_index + 1] == "advanced_model and rocm and MI325 and cards_1 and not nvidia_only"
    assert argv[run_level_index + 1] == "advanced_model"


@pytest.mark.parametrize(
    ("label", "pipeline_path", "timeout_minutes"),
    [
        ("Qwen3-TTS E2E Test", AMD_READY_PIPELINE, None),
        ("Qwen3-TTS Base E2E Test", AMD_MERGE_PIPELINE, 60),
    ],
    ids=["ready", "merge"],
)
def test_qwen3_tts_eager_warmup_parity_is_blocking(
    label: str,
    pipeline_path: Path,
    timeout_minutes: int | None,
) -> None:
    step = _find_step(label, pipeline_path)
    commands = step["commands"]
    path = "tests/model_executor/models/qwen3_tts/test_eager_decoder_warmup.py"
    marker = "core_model and rocm and cards_1"

    assert step["grade"] == "Blocking"
    assert step["agent_pool"] == "mi300_1"
    assert "artifacts/rocm-qwen3-tts-eager-warmup/**/*" in step["artifact_paths"]
    if timeout_minutes is not None:
        assert step["timeout_in_minutes"] == timeout_minutes

    collect_commands = [command for command in commands if AMD_COLLECTION_GUARD.name in command and path in command]
    assert len(collect_commands) == 1
    collect_argv = split(collect_commands[0])
    bash_at = collect_argv.index("bash")
    assert collect_argv[bash_at : bash_at + 3] == ["bash", str(AMD_COLLECTION_GUARD), "4"]
    assert path in collect_argv
    assert _marker_expressions({"commands": collect_commands}) == [marker]

    run_commands = [
        command
        for command in commands
        if AMD_COLLECTION_GUARD.name not in command and path in command and "pytest" in split(command)
    ]
    assert len(run_commands) == 1
    run_argv = split(run_commands[0])
    assert run_argv[:4] == ["timeout", "--signal=TERM", "--kill-after=1m", "8m"]
    assert _marker_expressions({"commands": run_commands}) == [marker]
    assert "--junitxml=" in run_commands[0]

    joined = "\n".join(commands)
    assert "Expected four eager decoder parity tests" in joined
    assert "Eager decoder parity did not fully pass" in joined


def test_qwen3_accuracy_defers_artifact_path_expansion() -> None:
    step = _find_step("Qwen3-Omni Accuracy", AMD_NIGHTLY_PIPELINE)
    staging_command = next(command for command in step["commands"] if "artifact_dir=" in command)

    # Dynamic pipelines are interpolated once during upload. Double dollars
    # preserve these variables for the GPU job's runtime shell.
    assert '"$$PWD"' in staging_command
    assert '"$${BUILDKITE_BUILD_CHECKOUT_PATH:?}"' in staging_command
    assert '"$$artifact_dir"' in staging_command
    assert step["artifact_paths"] == [
        "artifacts/rocm-qwen3-omni-accuracy/**/*",
        "tests/e2e/accuracy/qwen3_omni/results/qwen_omni_acc/*.json",
    ]


@pytest.mark.parametrize(
    "pipeline_path",
    [AMD_READY_PIPELINE, AMD_MERGE_PIPELINE],
    ids=["ready", "merge"],
)
def test_diffusion_cpu_suite_shard_contract(pipeline_path: Path) -> None:
    step = _find_diffusion_cpu_shard_step(pipeline_path)
    pytest_command = next(command for command in step["commands"] if "run_cpu_suite.py" in command)
    argv = split(pytest_command)

    assert step["label"].endswith("Shard %N/%t")
    assert step["parallelism"] == 5
    assert step["timeout_in_minutes"] == 60
    assert step["artifact_paths"] == [DIFFUSION_CPU_ARTIFACTS]
    assert argv[:7] == [
        "python",
        "-u",
        ".buildkite/amd/scripts/run_cpu_suite.py",
        "--timing-profile=.buildkite/amd/cpu-timings/diffusion-v1.json",
        "diffusion",
        "-sv",
        "tests/diffusion",
    ]
    assert argv[argv.index("-m") + 1] == DIFFUSION_CPU_MARKERS
    assert "--ignore=tests/diffusion/cache/test_teacache_extractors.py" in argv
    assert "--ignore=tests/diffusion/models/pi05/test_pi05_units.py" in argv
    assert [arg.removeprefix("--deselect=") for arg in argv if arg.startswith("--deselect=")] == (
        DIFFUSION_SLOW_CPU_NODES
    )
    assert not any(arg.startswith(("--num-shards", "--shard-id", "--junitxml")) for arg in argv)
    assert "|| true" not in pytest_command


@pytest.mark.parametrize(
    "pipeline_path",
    [AMD_READY_PIPELINE, AMD_MERGE_PIPELINE],
    ids=["ready", "merge"],
)
def test_diffusion_slow_cpu_cases_have_one_blocking_owner(pipeline_path: Path) -> None:
    step = _find_step(DIFFUSION_SLOW_CPU_LABEL, pipeline_path)
    pytest_command = next(command for command in step["commands"] if "run_cpu_suite.py" in command)
    argv = split(pytest_command)
    nodes = argv[argv.index("-sv") + 1 : argv.index("-m")]

    assert step["agent_pool"] == "mi300_1"
    assert step["depends_on"] == "amd-build"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert step["timeout_in_minutes"] == 40
    assert step["artifact_paths"] == [DIFFUSION_SLOW_CPU_ARTIFACTS]
    assert step["retry"] == {"automatic": [{"exit_status": 134, "limit": 1}]}
    assert "export VLLM_ROCM_USE_AITER=0" in step["commands"]
    assert argv[:5] == ["python", "-u", ".buildkite/amd/scripts/run_cpu_suite.py", "diffusion", "-sv"]
    assert nodes == DIFFUSION_SLOW_CPU_NODES
    assert argv[argv.index("-m") + 1] == DIFFUSION_CPU_MARKERS
    assert not any(arg.startswith(("--timing-profile", "--junitxml")) for arg in argv)
    assert "--num-shards" not in pytest_command
    assert "|| true" not in pytest_command

    shard = _find_diffusion_cpu_shard_step(pipeline_path)
    shard_argv = split(next(command for command in shard["commands"] if "run_cpu_suite.py" in command))
    shard_nodes = [arg.removeprefix("--deselect=") for arg in shard_argv if arg.startswith("--deselect=")]
    assert shard_nodes == nodes


def test_diffusion_slow_cpu_cases_stay_off_nightly() -> None:
    pipeline = _load_yaml(AMD_NIGHTLY_PIPELINE)
    labels = [step.get("label") for step in _walk_steps(pipeline["steps"])]
    assert DIFFUSION_SLOW_CPU_LABEL not in labels


AITER_MHA_CACHE_PREPARE = 'eval "$$(python .buildkite/amd/scripts/aiter_mha_cache.py prepare)"'
AITER_MHA_CACHE_PUBLISH = "python .buildkite/amd/scripts/aiter_mha_cache.py publish"
STABLE_AUDIO_LAYERWISE_NODE = (
    "tests/diffusion/offloader/test_diffusion_layerwise_offload.py"
    "::test_layerwise_offload_diffusion_model[stabilityai/stable-audio-open-1.0]"
)


def _assert_publish_follows_successful_pytest(command: str, pytest_marker: str) -> None:
    then_at = command.index("; then\n")
    else_at = command.index("\nelse\n")
    publish_at = command.index(AITER_MHA_CACHE_PUBLISH)

    assert command.startswith("if ")
    assert pytest_marker in command[:then_at]
    assert then_at < publish_at < else_at
    assert "pytest_status=$$?" in command[else_at:]
    assert 'exit "$${pytest_status}"' in command[else_at:]
    assert "&&" not in command


def _assert_build_scoped_aiter_mha_cache(step: dict, pytest_marker: str, *, publishes: bool) -> None:
    commands = step["commands"]
    prepare_at = commands.index(AITER_MHA_CACHE_PREPARE)
    pytest_at = next(index for index, command in enumerate(commands) if pytest_marker in command)

    assert prepare_at < pytest_at
    assert not any(command.strip() == AITER_MHA_CACHE_PUBLISH for command in commands)
    if publishes:
        _assert_publish_follows_successful_pytest(commands[pytest_at], pytest_marker)
    else:
        assert AITER_MHA_CACHE_PUBLISH not in "\n".join(commands)
    assert "AITER_JIT_DIR=" not in "\n".join(commands)
    assert "HF_HOME" not in "\n".join(commands)
    assert "GPU_ARCHS=" not in "\n".join(commands)
    assert all("DIFFUSION_ATTENTION_BACKEND" not in command for command in commands)


def test_z_image_merge_timeout_covers_cold_aiter_compile() -> None:
    step = _find_step("Diffusion Model Test")
    pytest_command = next(command for command in step["commands"] if "test_z_image.py" in command)
    condition = pytest_command.split("; then", 1)[0]

    assert split(condition)[1:3] == ["timeout", "55m"]
    _assert_build_scoped_aiter_mha_cache(
        step,
        "tests/e2e/offline_inference/test_z_image.py",
        publishes=True,
    )


@pytest.mark.parametrize(
    ("label", "pytest_marker"),
    [
        ("Custom Pipeline Test", "tests/e2e/features/custom_pipeline/"),
        ("Diffusion · Batch Test", "tests/diffusion/batching"),
        ("Diffusion · Model AITER MHA Test", "tests/diffusion/models/flux3/test_flux3_transformer.py"),
    ],
)
def test_ready_jobs_restore_bf16_aiter_module_without_publishing(label: str, pytest_marker: str) -> None:
    step = _find_step(label, AMD_READY_PIPELINE)

    assert step["agent_pool"] == "mi300_1"
    assert step["depends_on"] == "amd-fa-aiter"
    assert step["env"] == {"VLLM_OMNI_AITER_MHA_SAME_BUILD_STEP": "amd-fa-aiter"}
    assert step["mirror_hardwares"] == ["amdproduction"]
    _assert_build_scoped_aiter_mha_cache(step, pytest_marker, publishes=False)
    assert all("VLLM_ROCM_USE_AITER=0" not in command for command in step["commands"])


def test_rocm_fp8_v4_dense_selection() -> None:
    step = _find_step("ROCm FP8 - AITER MHA v4 dense", AMD_READY_PIPELINE)
    assert (step["agent_pool"], step["grade"]) == ("mi300_1", "NonBlocking")
    assert step["env"]["VLLM_ROCM_USE_AITER"] == "1"
    assert step["env"]["ROCM_DIFFUSION_RUN_LEVEL"] == "core_model"
    assert split(step["commands"][-1]) == [
        "bash",
        ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh",
        "1",
        "6",
        "30m",
        "rocm-fp8-v4-dense",
        "tests/diffusion/rocm_fp8/test_aiter_mha_v4_fp8.py",
        "-m",
        "core_model and diffusion and rocm and MI325 and cards_1",
    ]
    assert step["artifact_paths"] == ["artifacts/rocm-fp8-v4-dense/**/*"]


def test_ready_flashattention_publishes_bf16_aiter_module_on_success() -> None:
    step = _find_step("ROCm · FlashAttention/AITER GPU Coverage", AMD_READY_PIPELINE)
    pytest_commands = [command for command in step["commands"] if "pytest" in command]

    assert step["agent_pool"] == "mi300_1"
    assert step["key"] == "amd-fa-aiter"
    assert step["depends_on"] == "amd-build"
    assert "VLLM_OMNI_AITER_MHA_SAME_BUILD_STEP" not in step.get("env", {})
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert step["timeout_in_minutes"] == 60
    assert "export VLLM_ROCM_USE_AITER=1" in step["commands"]
    _assert_build_scoped_aiter_mha_cache(step, "tests/diffusion/attention/", publishes=True)
    assert len(pytest_commands) == 2
    assert all("-n 1" in command for command in pytest_commands)
    assert "tests/diffusion/models/mammoth_moda2/test_dit_attention_cuda.py" in pytest_commands[1]
    assert "core_model and rocm and MI325 and cards_1" in pytest_commands[0]
    assert AITER_MHA_CACHE_PUBLISH not in pytest_commands[1]


def test_stable_audio_layerwise_merge_owner_is_removed() -> None:
    pipeline = _load_yaml(AMD_MERGE_PIPELINE)
    labels = [step.get("label") for step in _walk_steps(pipeline["steps"])]
    assert "Diffusion Stable Audio Layerwise Offload Test (quarantined)" not in labels

    blocking = _find_step("Diffusion Model CPU offloading Test")
    commands = "\n".join(blocking["commands"])
    deselect = f"--deselect='{STABLE_AUDIO_LAYERWISE_NODE}'"

    assert blocking["grade"] == "Blocking"
    assert "export DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA" in blocking["commands"]
    assert AITER_MHA_CACHE_PREPARE not in blocking["commands"]
    assert "tests/diffusion/offloader/test_diffusion_cpu_offload.py" in commands
    assert "tests/diffusion/offloader/test_diffusion_layerwise_offload.py" in commands
    assert deselect in commands


def test_cosyvoice_ready_smoke_uses_sdpa() -> None:
    step = _find_step("CosyVoice3-TTS E2E Smoke (SDPA)", AMD_READY_PIPELINE)

    assert step["grade"] == "Blocking"
    assert step["retry"] == {"automatic": [{"exit_status": 134, "limit": 1}]}
    assert "export DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA" in step["commands"]

    pytest_command = next(command for command in step["commands"] if "pytest" in command)
    assert "tests/e2e/online_serving/test_cosyvoice3_tts_expansion.py::test_voice_clone_zh_002" in pytest_command


def test_cosyvoice_full_default_backend_suite_runs_nightly() -> None:
    step = _find_step("CosyVoice3-TTS E2E Test", AMD_NIGHTLY_PIPELINE)

    assert step["grade"] == "Blocking"
    assert step["timeout_in_minutes"] == 90
    assert step["retry"] == {"automatic": [{"exit_status": 134, "limit": 1}]}
    assert step["env"] == {
        "ROCM_E2E_LEVEL_MARKER": "slow",
        "ROCM_E2E_RUN_LEVEL": "core_model",
        "ROCM_E2E_TIMEOUT_MINUTES": "75",
    }
    assert step["artifact_paths"] == ["artifacts/rocm-cosyvoice3-e2e-nightly/**/*"]
    assert split(step["commands"][0]) == [
        "bash",
        ".buildkite/amd/scripts/run-rocm-full-model-nightly.sh",
        "tests/e2e/online_serving/test_cosyvoice3_tts_expansion.py",
        "3",
        "tts",
        "rocm-cosyvoice3-e2e-nightly",
    ]


@pytest.mark.parametrize(
    ("label", "expected_grade", "argv"),
    [
        (
            "Omni Full-Model Additions · 1-GPU",
            "Blocking",
            [
                "tests/e2e/offline_inference/test_qwen3_omni_colocate_async.py",
                "14",
                "omni",
                "rocm-omni-full-model-additions",
                "tests/e2e/online_serving/test_minicpmo_4_5_expansion.py",
                "tests/e2e/online_serving/test_joyai_vl_interaction.py",
                "tests/e2e/offline_inference/test_qwen3_omni.py",
            ],
        ),
        (
            "TTS Full-Model Additions · 1-GPU",
            "Blocking",
            [
                "tests/e2e/offline_inference/test_yue2.py",
                "11",
                "tts",
                "rocm-tts-full-model-additions",
                "tests/e2e/online_serving/test_chatterbox_expansion.py",
                "tests/e2e/online_serving/test_cosyvoice3_voice_isolation.py",
            ],
        ),
    ],
)
def test_cuda_function_gap_nightly_jobs(label: str, expected_grade: str, argv: list[str]) -> None:
    step = _find_step(label, AMD_NIGHTLY_PIPELINE)

    assert step["agent_pool"] == "mi300_1"
    assert step["grade"] == expected_grade
    assert step["timeout_in_minutes"] == 150
    assert step["env"]["ROCM_E2E_TIMEOUT_MINUTES"] == "135"
    assert step["retry"] == {"automatic": [{"exit_status": 134, "limit": 1}]}
    assert split(step["commands"][-1]) == ["bash", ".buildkite/amd/scripts/run-rocm-full-model-nightly.sh", *argv]


def test_tts_additions_restore_aiter_mha_and_cap_cpu_threads() -> None:
    step = _find_step("TTS Full-Model Additions · 1-GPU", AMD_NIGHTLY_PIPELINE)

    assert step["commands"][0] == 'eval "$$(python .buildkite/amd/scripts/aiter_mha_cache.py prepare)"'
    assert len(step["commands"]) == 2
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert step["env"][var] == "4"


_QUANTIZATION_LTX2_NODES = (
    "tests/diffusion/quantization/test_quantization_fp8.py::test_single_stage_ltx2_fp8_uses_less_memory",
    '"tests/diffusion/quantization/test_quantization_quality.py::test_quantization_quality[fp8_ltx2]"',
)


@pytest.mark.parametrize(
    ("label", "expected", "gguf"),
    [
        ("Diffusion · Quantization · 1-GPU", "1 16 165m rocm-diffusion-quantization", False),
        ("Diffusion · Quantization · GGUF · 1-GPU", "1 2 75m rocm-diffusion-quantization-gguf", True),
    ],
)
def test_diffusion_quantization_nightly_jobs_mirror_cuda_scopes(label: str, expected: str, gguf: bool) -> None:
    step = _find_step(label, AMD_NIGHTLY_PIPELINE)
    commands = step["commands"]
    command = "\n".join(commands)

    assert step["agent_pool"] == "mi300_1"
    expected_grade = "Blocking" if label == "Diffusion · Quantization · 1-GPU" else "NonBlocking"
    assert step["grade"] == expected_grade
    # test_hf_offline_check.py owns the offline opt-in and its dependency key.
    deps = [d for d in step["source_file_dependencies"] if d != "rocm_hf_offline"]
    assert deps == ["diffusion_quantization", "rocm_diffusion_nightly_runner"]
    assert f"run-rocm-diffusion-nightly.sh {expected}" in " ".join(command.split())
    if label == "Diffusion · Quantization · 1-GPU":
        assert (
            command.count(
                "-m '(core_model or full_model or slow) and diffusion and rocm and MI325 and cards_1 and not nvidia_only'"
            )
            == 1
        )
    elif label == "Diffusion · Quantization · GGUF · 1-GPU":
        assert command.count("-m 'slow and diffusion and rocm and MI325 and cards_1 and not nvidia_only'") == 1
    # The GGUF plugin replaces DiffusersPipelineLoader.load_weights; keep it
    # away from the online-quant CPU-offload cases.
    assert ('pip install "vllm-gguf-plugin==0.0.4"' in commands) is gguf
    _assert_build_scoped_aiter_mha_cache(step, "run-rocm-diffusion-nightly.sh", publishes=False)
    if label == "Diffusion · Quantization · 1-GPU":
        assert "--ignore=tests/diffusion/quantization/test_gguf_diffusion.py" in command
        assert all(f"--deselect {node}" in command for node in _QUANTIZATION_LTX2_NODES)
        # BAGEL's masked AITER module is built after the cache sets AITER_JIT_DIR.
        warm_at = next(index for index, item in enumerate(commands) if "flash_attn_func(q, q, q, causal=True)" in item)
        assert commands.index(AITER_MHA_CACHE_PREPARE) < warm_at < len(commands) - 1


@pytest.mark.parametrize(
    ("label", "pool", "expected", "marker"),
    [
        (
            "ROCm · Distributed Test · 1-GPU",
            "mi300_1",
            "1 27 20m rocm-distributed-1gpu",
            "-m 'core_model and rocm and MI325 and not cards_2'",
        ),
        (
            "ROCm · Distributed Test · 2-GPU",
            "mi300_2",
            "2 8 20m rocm-distributed-2gpu",
            "-m 'core_model and rocm and MI325 and cards_2'",
        ),
    ],
)
def test_distributed_ready_jobs_mirror_cuda_scopes(label: str, pool: str, expected: str, marker: str) -> None:
    step = _find_step(label, AMD_READY_PIPELINE)
    command = " ".join("\n".join(step["commands"]).split())

    assert step["agent_pool"] == pool
    assert step["grade"] == "Blocking"
    assert step["env"]["ROCM_DIFFUSION_RUN_LEVEL"] == "core_model"
    assert f"run-rocm-diffusion-nightly.sh {expected} tests/distributed/omni_connectors/ {marker}" in command
    # Only the single-process Mooncake connector tests need the TCP path.
    assert ("MC_DISABLE_HIP" in step["env"]) is (pool == "mi300_1")


@pytest.mark.parametrize(
    ("label", "pool", "expected", "config", "cards", "grade"),
    [
        (
            "Diffusion X2I · Perf · Qwen-Image-2.1 · 1-GPU",
            "mi300_1",
            "1 5 165m rocm-perf-qwen-image-21-1gpu",
            "test_qwen_image_21_vllm_omni",
            1,
            "NonBlocking",
        ),
        (
            "Diffusion X2I · Perf · Qwen-Image-2.1 Ulysses · 4-GPU",
            "mi300_4",
            "4 1 25m rocm-perf-qwen-image-21-4gpu",
            "test_qwen_image_21_vllm_omni",
            4,
            "NonBlocking",
        ),
        (
            "Diffusion X2I · Perf · MiniMax-H3-Image · 4-GPU",
            "mi300_4",
            "4 2 165m rocm-perf-minimax-h3-image-4gpu",
            "test_minimax_h3_image_vllm_omni",
            4,
            "Blocking",
        ),
        (
            "Diffusion X2V · Perf · Wan2.2 I2V · 1-GPU",
            "mi300_1",
            "1 1 165m rocm-perf-wan22-i2v-1gpu",
            "test_wan22_i2v_vllm_omni",
            1,
            "NonBlocking",
        ),
        (
            "Diffusion X2V · Perf · Wan2.2 I2V · 2-GPU",
            "mi300_2",
            "2 2 165m rocm-perf-wan22-i2v-2gpu",
            "test_wan22_i2v_vllm_omni",
            2,
            "NonBlocking",
        ),
        (
            "Diffusion X2V · Perf · MiniMax-H3 · 4-GPU",
            "mi300_4",
            "4 4 165m rocm-perf-minimax-h3-4gpu",
            "test_minimax_h3_vllm_omni",
            4,
            "NonBlocking",
        ),
    ],
)
def test_diffusion_perf_nightly_jobs_mirror_cuda_perf(
    label: str, pool: str, expected: str, config: str, cards: int, grade: str
) -> None:
    step = _find_step(label, AMD_NIGHTLY_PIPELINE)
    command = " ".join("\n".join(step["commands"]).split())
    artifact = expected.split()[-1]

    assert step["agent_pool"] == pool
    assert step["grade"] == grade
    assert step["artifact_paths"] == [f"artifacts/{artifact}/**/*"]
    _assert_build_scoped_aiter_mha_cache(step, "run-rocm-diffusion-nightly.sh", publishes=False)
    baseline_flag = {
        "test_minimax_h3_image_vllm_omni": "",
        "test_wan22_i2v_vllm_omni": " --require-baseline",
    }.get(config, " --assert-baseline")
    # Results land in the uploaded artifact directory.
    assert (
        f'export BENCHMARK_DIR="$${{BUILDKITE_BUILD_CHECKOUT_PATH:?}}/artifacts/{artifact}/benchmark-results"'
        in command
    )
    assert (
        f"run-rocm-diffusion-nightly.sh {expected} tests/dfx/perf/scripts/run_benchmark.py "
        f"--test-config-file tests/dfx/perf/tests/{config}.json{baseline_flag} "
        f"-m 'full_model and diffusion and rocm and MI325 and cards_{cards}'"
    ) in command


def test_qwen_image_21_ulysses_nightly_shares_the_cuda_workload() -> None:
    step = _find_step("Diffusion X2I · Perf · Qwen-Image-2.1 Ulysses · 4-GPU", AMD_NIGHTLY_PIPELINE)
    assert step["timeout_in_minutes"] == 60
    assert step["env"]["NCCL_DEBUG"] == "INFO"
    assert step["env"]["NCCL_DEBUG_SUBSYS"] == "INIT,COLL"
    assert step["env"]["DIFFUSION_ATTENTION_BACKEND"] == "TORCH_SDPA"
    log = "$${BUILDKITE_BUILD_CHECKOUT_PATH:?}/artifacts/rocm-perf-qwen-image-21-4gpu/rccl-%h-%p.log"
    assert f'export NCCL_DEBUG_FILE="{log}"' in step["commands"]

    config = Path("tests/dfx/perf/tests/test_qwen_image_21_vllm_omni.json")
    cases = json.loads(config.read_text(encoding="utf-8"))
    (case,) = [case for case in cases if case["test_name"] == "test_qwen_image_21_ulysses4"]
    hardware = {"res": {"cuda": ["H100", "B200"], "rocm": "MI325"}, "num_cards": 4}
    assert {"hardware_marks": hardware} in case["mark"]
    assert "full_model" in case["mark"] and "diffusion" in case["mark"]
    assert case["server_params"]["serve_args"]["ulysses-degree"] == 4
    assert case["server_params"]["model"] == step["env"]["VLLM_CI_PREWARM_HF_MODELS"]
    assert [p["name"] for p in case["benchmark_params"] if p.get("enabled", True)] == ["512x512_steps20"]


def test_lingbot_world_accuracy_runs_the_cuda_tests_with_the_rocm_profile() -> None:
    step = _find_step("LingBot World Accuracy · 2-GPU", AMD_NIGHTLY_PIPELINE)
    assert (step["agent_pool"], step["grade"]) == ("mi300_2", "Blocking")
    command = step["commands"][-1]
    for test in ("test_precision", "test_wbench", "test_vbench"):
        assert f"tests/e2e/accuracy/lingbot_world/{test}.py" in command
    assert "--lingbot-profile=tests/e2e/accuracy/lingbot_world/configs/rocm.json" in command
    assert "--lingbot-output=tests/e2e/accuracy/results/lingbot_world/rocm" in command
    assert "tests/e2e/accuracy/results/lingbot_world/rocm/**/*" in step["artifact_paths"]
    assert "requirements/video-quality-rocm.txt" in AMD_SOURCE_DEPENDENCIES.read_text(encoding="utf-8")


def test_minimax_h3_50step_uses_a_separate_nightly_budget() -> None:
    short = _find_step("Diffusion X2V · Perf · MiniMax-H3 · 4-GPU", AMD_NIGHTLY_PIPELINE)
    long = _find_step("Diffusion X2V · Perf · MiniMax-H3 50-step · 4-GPU", AMD_NIGHTLY_PIPELINE)
    assert (long["agent_pool"], long["grade"]) == ("mi300_4", "NonBlocking")
    assert long["artifact_paths"] != short["artifact_paths"]
    args = split(long["commands"][-1])
    short_args = split(short["commands"][-1])
    assert args[2:4] == ["4", "1"]
    name = "test_minimax_h3_t2v_50step_4gpu_mi300"
    assert args[args.index("-k") + 1] == name
    assert short_args[short_args.index("-k") + 1] == f"not {name}"
    config = Path(args[args.index("--test-config-file") + 1])
    cases = {c["test_name"]: c for c in json.loads(config.read_text(encoding="utf-8"))}
    assert cases[name]["mark"] == cases["test_minimax_h3_t2v_4gpu_mi300"]["mark"]
    assert cases[name]["server_params"] == cases["test_minimax_h3_t2v_4gpu_mi300"]["server_params"]

    def workload(params: list[dict]) -> list[dict]:
        return [{key: value for key, value in point.items() if key != "baseline"} for point in params]

    cuda_params = cases["test_minimax_h3_t2v_50step_4gpu"]["benchmark_params"]
    assert workload(cases[name]["benchmark_params"]) == workload(cuda_params)
    assert "baseline" not in cases[name]["benchmark_params"][0]
    h100 = cuda_params[0]["baseline"]
    assert set(h100) == {"H100"}
    assert set(h100["H100"]) == {"mean_e2el_ms"}
    assert h100["H100"]["mean_e2el_ms"] > 0
    deps = _load_yaml(AMD_SOURCE_DEPENDENCIES)["source_file_dependencies"]
    assert cases[name]["benchmark_params"][0]["dataset_path"] in deps["diffusion_minimax_h3_perf"]


def test_lingbot_video_perf_job_is_removed() -> None:
    label = "Diffusion X2V · Perf · LingBot-Video Dense · 1-GPU"
    for pipeline_path in (AMD_NIGHTLY_PIPELINE, AMD_WEEKLY_PIPELINE, AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        assert label not in pipeline_path.read_text(encoding="utf-8")
    assert not Path("tests/dfx/perf/tests/test_lingbot_video_vllm_omni.json").exists()


def test_voxtral_and_chatterbox_perf_jobs_are_removed() -> None:
    removed_labels = ("Voxtral TTS C1 Latency", "Voxtral TTS Perf", "Chatterbox TTS Perf")
    removed_cases = (
        "test_voxtral_tts",
        "test_chatterbox_turbo_graph",
        "test_chatterbox_turbo_eager",
        "test_chatterbox_original_graph",
        "test_chatterbox_original_eager",
    )
    for pipeline_path in (AMD_NIGHTLY_PIPELINE, AMD_WEEKLY_PIPELINE, AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        text = pipeline_path.read_text(encoding="utf-8")
        for label in removed_labels:
            assert label not in text
    cases = {case["test_name"] for case in json.loads(Path("tests/dfx/perf/tests/test_tts.json").read_text())}
    assert cases.isdisjoint(removed_cases)
    assert {"test_qwen3_tts_base", "test_qwen3_tts_customvoice", "test_qwen3_tts_voicedesign"} <= cases


def test_wan22_i2v_has_mi300_references_for_every_nightly_shape() -> None:
    configs = json.loads(Path("tests/dfx/perf/tests/test_wan22_i2v_vllm_omni.json").read_text(encoding="utf-8"))
    cards = []
    for config in configs:
        hardware = config["mark"][0]["hardware_marks"]
        if hardware["res"].get("rocm") != "MI325":
            continue
        for params in config["benchmark_params"]:
            if not params.get("enabled", True):
                continue
            cards.append(hardware["num_cards"])
            baseline = params["baseline"]["MI300"]
            assert {"request_throughput", "mean_e2el_ms", "mean_peak_memory_mb"} <= baseline.keys()
            assert all(value > 0 for value in baseline.values())
    assert sorted(cards) == [1, 2, 2]


def test_wan22_autoround_nightly_job_mirrors_cuda_function_test() -> None:
    step = _find_step("Diffusion X2V · Wan2.2 AutoRound · 1-GPU", AMD_NIGHTLY_PIPELINE)

    assert step["agent_pool"] == "mi300_1"
    assert step["grade"] == "NonBlocking"
    assert step["env"]["VLLM_ROCM_USE_AITER"] == "0"
    assert step["env"]["DIFFUSION_ATTENTION_BACKEND"] == "TORCH_SDPA"
    assert (
        "run-rocm-full-model-nightly.sh tests/e2e/offline_inference/test_wan22_autoround_w4a16_expansion.py 8 "
        "diffusion rocm-wan22-autoround"
    ) in " ".join("\n".join(step["commands"]).split())


def test_qwen3_omni_realtime_merge_job_mirrors_cuda_h100_entrypoints() -> None:
    step = _find_step("MERGE · Qwen3-Omni Realtime and Duplex Entrypoints · 2-GPU", AMD_MERGE_PIPELINE)
    commands = "\n".join(step["commands"])
    marker = "-m 'advanced_model and omni and rocm and MI325 and cards_2 and not nvidia_only'"

    assert step["agent_pool"] == "mi300_2"
    assert step["grade"] == "Blocking"
    assert step["source_file_dependencies"] == "omni_qwen3_omni_duplex_playback_function"
    expected_cases = 32
    assert f"assert-pytest-collection.sh {expected_cases} " in commands
    assert f"if tests != {expected_cases} or skipped != 0" in commands
    assert f"Expected exactly {expected_cases} executed Qwen3-Omni" in commands
    assert commands.count(marker) == 2
    for path in (
        "tests/entrypoints/openai_api/test_qwen3_omni_duplex_playback.py",
        "tests/entrypoints/openai_api/test_qwen3_omni_realtime_websocket.py",
    ):
        assert commands.count(path) == 2


def test_amd_template_preserves_step_retry_policy() -> None:
    template = AMD_TEMPLATE.read_text(encoding="utf-8")
    # Both grouped and top-level AMD steps must preserve an explicit retry
    # policy when the source suite is rendered into the uploaded pipeline.
    assert template.count("{% if step.retry %}") == 2
    assert template.count("{% for retry_rule in step.retry.automatic %}") == 2


def test_amd_template_supplies_a_server_verified_aiter_artifact_source() -> None:
    template = AMD_TEMPLATE.read_text(encoding="utf-8")
    bootstrap = AMD_BOOTSTRAP.read_text(encoding="utf-8")

    assert template.count("VLLM_OMNI_AITER_MHA_TRUSTED_COMMIT") == 2
    assert "VLLM_AITER_MHA_TRUSTED_COMMIT=$(git cat-file -p HEAD | sed -n 's/^parent //p' | head -n 1)" in bootstrap
    assert "VLLM_AITER_MHA_TRUSTED_COMMIT=$DIFF_BASE" in bootstrap
    assert bootstrap.count("git merge-base origin/main HEAD") == 1
    assert '-D vllm_merge_base_commit="$DIFF_BASE"' in bootstrap
    assert '-D vllm_aiter_mha_trusted_commit="$VLLM_AITER_MHA_TRUSTED_COMMIT"' in bootstrap


def test_weekly_reliability_is_distinct_from_nightly() -> None:
    weekly = _load_yaml(AMD_WEEKLY_PIPELINE)
    nightly = AMD_NIGHTLY_PIPELINE.read_text(encoding="utf-8")
    group = weekly["steps"][0]
    jobs = {
        "Reliability Test · qwen3-omni": (
            "mi300_2",
            "slow and rocm and MI325 and cards_2",
            "tests/dfx/reliability/test_qwen3_omni.py",
        ),
        "Reliability Test · qwen3-omni replicas": (
            "mi300_4",
            "slow and rocm and MI325 and cards_4",
            "tests/dfx/reliability/test_qwen3_omni_replica.py",
        ),
        "Reliability Test · wan22": (
            "mi300_2",
            "slow and rocm and MI325 and cards_2",
            "tests/dfx/reliability/test_wan22.py",
        ),
        "Reliability Test · hunyuan-image": (
            "mi300_4",
            "slow and rocm and MI325 and cards_4",
            "tests/dfx/reliability/test_hunyuan_image.py",
        ),
        "Reliability Test · minicpmo-4.5": (
            "mi300_1",
            "slow and rocm and MI325 and cards_1",
            "tests/dfx/reliability/test_minicpmo_4_5.py",
        ),
        "Reliability Test · minicpmo-4.5 replicas": (
            "mi300_4",
            "slow and rocm and MI325 and cards_3",
            "tests/dfx/reliability/test_minicpmo_4_5_replica.py",
        ),
        "Reliability Test · Invalid parameters · MI300 · Single-GPU": (
            "mi300_1",
            "slow and rocm and MI325 and H100 and cards_1",
            "tests/dfx/reliability/invalid_param_test/",
        ),
        "Reliability Test · Invalid parameters · MI300 · 2-GPU": (
            "mi300_2",
            "slow and rocm and MI325 and H100 and cards_2",
            "test_invalid_omni_chat.py",
        ),
        "Reliability Test · Invalid parameters · Audio · MI300 · Single-GPU": (
            "mi300_1",
            "slow and rocm and MI325 and L4 and cards_1",
            "tests/dfx/reliability/invalid_param_test/",
        ),
    }

    assert group["group"] == "Reliability Test"
    assert "if" not in group
    assert [step["label"] for step in group["steps"]] == list(jobs)
    for step in group["steps"]:
        pool, marker, filename = jobs[step["label"]]
        command = "\n".join(step["commands"])
        assert "if" not in step
        assert step["agent_pool"] == pool
        assert step["grade"] == "Blocking"
        assert step["depends_on"] == "amd-build"
        assert marker in command
        assert filename in command
        assert filename not in nightly
    assert "tests/dfx/reliability/" not in nightly
    assert "Qwen3-Omni Function Expansion" not in AMD_WEEKLY_PIPELINE.read_text(encoding="utf-8")
    hunyuan_step = _find_step("Reliability Test · hunyuan-image", AMD_WEEKLY_PIPELINE)
    hunyuan_command = "\n".join(hunyuan_step["commands"])
    assert "test_hunyuan_image_ep_startup.py" not in hunyuan_command

    guarded_jobs = {
        "Reliability Test · qwen3-omni": {
            "artifact_path": "artifacts/rocm-qwen3-omni-reliability/**/*",
            "artifact_env": "ROCM_QWEN3_RELIABILITY_ARTIFACT_DIR",
            "expected_nodes": 14,
            "expected_skipped": 4,
            "timeout": "220m",
            "collection_message": "Expected exactly 14 Qwen3-Omni reliability nodes",
            "junit_message": ("Expected exactly 14 executed Qwen3-Omni reliability tests with 4 known skips"),
        },
        "Reliability Test · qwen3-omni replicas": {
            "artifact_path": "artifacts/rocm-qwen3-omni-replica-reliability/**/*",
            "artifact_env": "ROCM_QWEN3_REPLICA_ARTIFACT_DIR",
            "expected_nodes": 5,
            "expected_skipped": 1,
            "timeout": "220m",
            "collection_message": "Expected exactly 5 Qwen3-Omni replica reliability nodes",
            "junit_message": ("Expected exactly 5 executed Qwen3-Omni replica reliability tests with 1 known skip"),
        },
        "Reliability Test · wan22": {
            "artifact_path": "artifacts/rocm-wan22-reliability/**/*",
            "artifact_env": "ROCM_WAN22_RELIABILITY_ARTIFACT_DIR",
            "expected_nodes": 13,
            "expected_skipped": 0,
            "timeout": "220m",
            "collection_message": "Expected exactly 13 Wan2.2 reliability nodes",
            "junit_message": "Expected exactly 13 executed Wan2.2 reliability tests with no skips",
        },
        "Reliability Test · minicpmo-4.5": {
            "artifact_path": "artifacts/rocm-minicpmo-reliability/**/*",
            "artifact_env": "ROCM_MINICPMO_RELIABILITY_ARTIFACT_DIR",
            "expected_nodes": 14,
            "expected_skipped": 0,
            "timeout": "220m",
            "collection_message": "Expected exactly 14 MiniCPM-o 4.5 reliability nodes",
            "junit_message": "Expected exactly 14 executed MiniCPM-o 4.5 reliability tests with no skips",
        },
        "Reliability Test · minicpmo-4.5 replicas": {
            "artifact_path": "artifacts/rocm-minicpmo-replica-reliability/**/*",
            "artifact_env": "ROCM_MINICPMO_REPLICA_ARTIFACT_DIR",
            "expected_nodes": 5,
            "expected_skipped": 1,
            "timeout": "220m",
            "collection_message": "Expected exactly 5 MiniCPM-o 4.5 replica reliability nodes",
            "junit_message": ("Expected exactly 5 executed MiniCPM-o 4.5 replica reliability tests with 1 known skip"),
        },
        "Reliability Test · Invalid parameters · MI300 · Single-GPU": {
            "artifact_path": "artifacts/rocm-invalid-parameters-single/**/*",
            "artifact_env": "ROCM_INVALID_PARAMETERS_SINGLE_ARTIFACT_DIR",
            "expected_nodes": 38,
            "expected_skipped": 5,
            "timeout": "75m",
            "collection_message": "Expected exactly 38 single-GPU invalid-parameter nodes",
            "junit_message": "Expected exactly 38 single-GPU invalid-parameter tests with 5 known skips",
        },
        "Reliability Test · Invalid parameters · MI300 · 2-GPU": {
            "artifact_path": "artifacts/rocm-invalid-parameters-reliability/**/*",
            "artifact_env": "ROCM_INVALID_PARAMETERS_ARTIFACT_DIR",
            "expected_nodes": 18,
            "expected_skipped": 0,
            "timeout": "75m",
            "collection_message": "Expected exactly 18 invalid-parameter reliability nodes",
            "junit_message": "Expected exactly 18 executed invalid-parameter reliability tests",
        },
        "Reliability Test · Invalid parameters · Audio · MI300 · Single-GPU": {
            "artifact_path": "artifacts/rocm-invalid-parameters-audio/**/*",
            "artifact_env": "ROCM_INVALID_PARAMETERS_AUDIO_ARTIFACT_DIR",
            "expected_nodes": 85,
            "expected_skipped": 26,
            "timeout": "105m",
            "collection_message": "Expected exactly 85 audio invalid-parameter nodes",
            "junit_message": "Expected exactly 85 audio invalid-parameter tests with 26 known skips",
        },
    }
    for label, expected in guarded_jobs.items():
        step = _find_step(label, AMD_WEEKLY_PIPELINE)
        command = "\n".join(step["commands"])
        artifact_env = cast(str, expected["artifact_env"])
        expected_nodes = cast(int, expected["expected_nodes"])
        expected_skipped = cast(int, expected["expected_skipped"])
        collection_message = cast(str, expected["collection_message"])
        junit_message = cast(str, expected["junit_message"])

        assert step["artifact_paths"] == [expected["artifact_path"]]
        assert "--collect-only" in command
        assert command.count("--shard-id=0 --num-shards=1") == 2
        assert collection_message in command
        assert f"timeout --signal=TERM --kill-after=2m {expected['timeout']}" in command
        assert f'--junitxml="$${artifact_env}/pytest.xml"' in command
        assert f'tee "$${artifact_env}/pytest.log"' in command
        assert f'tail -n 100 "$${artifact_env}/pytest.log"' in command
        assert 'exit "$${PIPESTATUS[0]}"' in command
        assert junit_message in command
        assert f"tests != {expected_nodes} or skipped != {expected_skipped}" in command


def test_weekly_replica_reliability_is_blocking_rocm_coverage() -> None:
    jobs = {
        "Reliability Test · qwen3-omni replicas": (
            "omni_qwen3_omni_replica_reliability",
            Path("tests/dfx/reliability/test_qwen3_omni_replica.py"),
            "slow and rocm and MI325 and cards_4",
        ),
        "Reliability Test · minicpmo-4.5 replicas": (
            "omni_minicpmo_4_5_replica_reliability",
            Path("tests/dfx/reliability/test_minicpmo_4_5_replica.py"),
            "slow and rocm and MI325 and cards_3",
        ),
    }

    for label, (dependency, source_path, marker) in jobs.items():
        step = _find_step(label, AMD_WEEKLY_PIPELINE)
        command = "\n".join(step["commands"])

        assert step["grade"] == "Blocking"
        assert step["agent_pool"] == "mi300_4"
        assert step["depends_on"] == "amd-build"
        assert step["mirror_hardwares"] == ["amdproduction"]
        assert step["timeout_in_minutes"] == 240
        assert step["source_file_dependencies"] == dependency
        assert "retry" not in step
        assert marker in command

        source = source_path.read_text(encoding="utf-8")
        assert 'res = {"cuda": "H100", "rocm": "MI325"}' in source
        assert "10391" not in source
        assert source.count("10378") == 1
        for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE, AMD_NIGHTLY_PIPELINE):
            assert label not in pipeline_path.read_text(encoding="utf-8")


def test_weekly_invalid_parameter_single_gpu_jobs_use_sdpa() -> None:
    group = _find_group("Reliability Test", AMD_WEEKLY_PIPELINE)
    affected_labels = {
        "Reliability Test · Invalid parameters · MI300 · Single-GPU",
        "Reliability Test · Invalid parameters · Audio · MI300 · Single-GPU",
    }
    expected_env = {
        "VLLM_ROCM_USE_AITER": "0",
        "DIFFUSION_ATTENTION_BACKEND": "TORCH_SDPA",
    }

    invalid_parameter_steps = {step["label"]: step for step in group["steps"] if "Invalid parameters" in step["label"]}
    assert affected_labels < invalid_parameter_steps.keys()
    for label, step in invalid_parameter_steps.items():
        if label in affected_labels:
            assert step["env"] == expected_env
        else:
            env = step.get("env", {})
            assert "VLLM_ROCM_USE_AITER" not in env
            assert "DIFFUSION_ATTENTION_BACKEND" not in env


@pytest.mark.parametrize(
    "case",
    ("pass", "unexpected-skip", "zero-tests", "pytest-failure", "timeout"),
)
@pytest.mark.parametrize(
    (
        "step_label",
        "artifact_env",
        "job_id_prefix",
        "expected_tests",
        "expected_skipped",
        "expected_message",
    ),
    (
        (
            "Reliability Test · qwen3-omni",
            "ROCM_QWEN3_RELIABILITY_ARTIFACT_DIR",
            "qwen3-reliability-guard",
            14,
            4,
            "Expected exactly 14 executed Qwen3-Omni reliability tests with 4 known skips",
        ),
        (
            "Reliability Test · qwen3-omni replicas",
            "ROCM_QWEN3_REPLICA_ARTIFACT_DIR",
            "qwen3-replica-reliability-guard",
            5,
            1,
            "Expected exactly 5 executed Qwen3-Omni replica reliability tests with 1 known skip",
        ),
        (
            "Reliability Test · wan22",
            "ROCM_WAN22_RELIABILITY_ARTIFACT_DIR",
            "wan22-reliability-guard",
            13,
            0,
            "Expected exactly 13 executed Wan2.2 reliability tests with no skips",
        ),
        (
            "Reliability Test · hunyuan-image",
            "ROCM_HUNYUAN_RELIABILITY_ARTIFACT_DIR",
            "hunyuan-reliability-guard",
            13,
            0,
            "Expected exactly 13 executed HunyuanImage reliability tests with no skips",
        ),
        (
            "Reliability Test · minicpmo-4.5",
            "ROCM_MINICPMO_RELIABILITY_ARTIFACT_DIR",
            "minicpmo-reliability-guard",
            14,
            0,
            "Expected exactly 14 executed MiniCPM-o 4.5 reliability tests with no skips",
        ),
        (
            "Reliability Test · minicpmo-4.5 replicas",
            "ROCM_MINICPMO_REPLICA_ARTIFACT_DIR",
            "minicpmo-replica-reliability-guard",
            5,
            1,
            "Expected exactly 5 executed MiniCPM-o 4.5 replica reliability tests with 1 known skip",
        ),
        (
            "Reliability Test · Invalid parameters · MI300 · Single-GPU",
            "ROCM_INVALID_PARAMETERS_SINGLE_ARTIFACT_DIR",
            "invalid-parameters-single-reliability-guard",
            38,
            5,
            "Expected exactly 38 single-GPU invalid-parameter tests with 5 known skips",
        ),
        (
            "Reliability Test · Invalid parameters · MI300 · 2-GPU",
            "ROCM_INVALID_PARAMETERS_ARTIFACT_DIR",
            "invalid-parameters-reliability-guard",
            18,
            0,
            "Expected exactly 18 executed invalid-parameter reliability tests",
        ),
        (
            "Reliability Test · Invalid parameters · Audio · MI300 · Single-GPU",
            "ROCM_INVALID_PARAMETERS_AUDIO_ARTIFACT_DIR",
            "invalid-parameters-audio-reliability-guard",
            85,
            26,
            "Expected exactly 85 audio invalid-parameter tests with 26 known skips",
        ),
    ),
    ids=(
        "qwen3-omni",
        "qwen3-omni-replicas",
        "wan22",
        "hunyuan-image",
        "minicpmo",
        "minicpmo-replicas",
        "invalid-parameters-single",
        "invalid-parameters-2gpu",
        "audio",
    ),
)
def test_weekly_reliability_executes_junit_guard_before_exit(
    tmp_path: Path,
    case: str,
    step_label: str,
    artifact_env: str,
    job_id_prefix: str,
    expected_tests: int,
    expected_skipped: int,
    expected_message: str,
) -> None:
    pytest_status = 0
    tests = expected_tests
    skipped = expected_skipped
    timeout_status = None
    expected_status = 0

    if case == "unexpected-skip":
        skipped += 1
        expected_status = 5
    elif case == "zero-tests":
        tests = 0
        expected_status = 5
    elif case == "pytest-failure":
        pytest_status = 1
        expected_status = 1
    elif case == "timeout":
        timeout_status = 124
        expected_status = 124

    _assert_nightly_junit_guard(
        tmp_path,
        pipeline_path=AMD_WEEKLY_PIPELINE,
        step_label=step_label,
        command_fragment="pytest -s -v -ra",
        expected_message=expected_message,
        artifact_env=artifact_env,
        job_id_prefix=job_id_prefix,
        pytest_status=pytest_status,
        tests=tests,
        skipped=skipped,
        timeout_status=timeout_status,
        expected_status=expected_status,
    )


def test_hunyuan_rocm_reliability_disables_expert_parallel() -> None:
    from vllm_omni.config.stage_config import resolve_deploy_yaml

    base = resolve_deploy_yaml("vllm_omni/deploy/hunyuan_image3_dit.yaml")
    base_parallel = base["stages"][0]["parallel_config"]
    reliability = Path("tests/dfx/reliability/test_hunyuan_image.py").read_text(encoding="utf-8")
    reliability_fixtures = Path("tests/dfx/conftest.py").read_text(encoding="utf-8")
    startup = Path("tests/dfx/reliability/test_hunyuan_image_ep_startup.py").read_text(encoding="utf-8")
    step = _find_step("HunyuanImage Expert Parallel Startup", AMD_WEEKLY_PIPELINE)
    command = "\n".join(step["commands"])
    reliability_step = _find_step("Reliability Test · hunyuan-image", AMD_WEEKLY_PIPELINE)
    reliability_command = "\n".join(reliability_step["commands"])
    dependencies = _load_yaml(AMD_SOURCE_DEPENDENCIES)["source_file_dependencies"][
        "diffusion_hunyuan_image3_reliability"
    ]

    assert base_parallel["enable_expert_parallel"] is True
    assert base_parallel["tensor_parallel_size"] == 4
    assert "current_omni_platform.is_rocm()" in reliability
    assert "hunyuan_image3_dit.yaml" in reliability
    assert '"parallel_config.enable_expert_parallel": False' in reliability
    assert 'params["update"]' in reliability
    assert 'params["stage_init_timeout"] = 1800' in reliability
    assert 'params["init_timeout"] = 2100' in reliability
    assert 'stage_init_timeout=runtime_params_by_name[test_name].get("stage_init_timeout")' in reliability_fixtures
    assert 'init_timeout=runtime_params_by_name[test_name].get("init_timeout")' in reliability_fixtures
    assert "hunyuan_image3_dit_rocm_reliability.yaml" not in reliability
    assert "hunyuan_image3_dit.yaml" in startup
    assert "send_health_http_request" in startup
    assert "send_images_generations_http_request" not in startup
    assert "hunyuan_image3_dit_rocm_reliability.yaml" not in startup
    assert step["agent_pool"] == "mi300_4"
    assert step["grade"] == "Blocking"
    assert step["depends_on"] == "amd-build"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["timeout_in_minutes"] == 45
    assert step["source_file_dependencies"] == "diffusion_hunyuan_image3_reliability"
    assert step["artifact_paths"] == ["artifacts/rocm-hunyuan-image-ep-startup/**/*"]
    assert "full_model and slow and diffusion and rocm and MI325 and cards_4" in command
    assert "test_hunyuan_image_ep_startup.py" in command
    assert "Expected exactly one HunyuanImage expert-parallel startup node" in command
    assert command.count("--shard-id=0 --num-shards=1") == 2
    assert "timeout --signal=TERM --kill-after=2m 30m" in command
    assert "Expected exactly one executed HunyuanImage expert-parallel startup test" in command
    assert "skipped != 0" in command
    assert reliability_step["source_file_dependencies"] == "diffusion_hunyuan_image3_reliability"
    assert reliability_step["env"] == {
        "VLLM_ROCM_USE_AITER": "0",
        "DIFFUSION_ATTENTION_BACKEND": "TORCH_SDPA",
    }
    assert reliability_step["artifact_paths"] == ["artifacts/rocm-hunyuan-image-reliability/**/*"]
    assert reliability_command.count("--shard-id=0 --num-shards=1") == 2
    assert "Expected exactly 13 HunyuanImage reliability nodes" in reliability_command
    assert "Expected exactly 13 executed HunyuanImage reliability tests with no skips" in reliability_command
    assert "skipped != 0" in reliability_command
    assert "vllm_omni/deploy/hunyuan_image3_dit_rocm_reliability.yaml" not in dependencies
    assert "tests/dfx/reliability/test_hunyuan_image_ep_startup.py" in dependencies
    assert "env" not in step
    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE, AMD_NIGHTLY_PIPELINE):
        assert "HunyuanImage Expert Parallel Startup" not in pipeline_path.read_text(encoding="utf-8")


def test_weekly_omni_e2e_is_full_weight_and_weekly_only() -> None:
    weekly_text = AMD_WEEKLY_PIPELINE.read_text(encoding="utf-8")
    group = _find_group("Omni E2E Weekly", AMD_WEEKLY_PIPELINE)
    jobs = {
        "MiMo-Audio · 1-GPU": (
            "mi300_1",
            120,
            "cards_1",
            "tests/e2e/online_serving/test_mimo_audio_expansion.py",
            ("test_text_to_text_001",),
            "artifacts/rocm-mimo-audio-weekly/**/*",
            "Expected exactly one MiMo-Audio ROCm node",
            "omni_mimo_audio_function",
            "Expected exactly one executed MiMo-Audio test",
        ),
        "Covo-Audio · 1-GPU": (
            "mi300_1",
            180,
            "cards_1",
            "tests/e2e/online_serving/test_covo_audio_expansion.py",
            ("test_audio_to_audio_001", "test_audio_to_audio"),
            "artifacts/rocm-covo-audio-weekly/**/*",
            "Expected exactly two Covo-Audio ROCm nodes",
            "omni_covo_audio_function",
            "Expected exactly two executed Covo-Audio tests",
        ),
        "Ming-flash-omni offline · 4-GPU": (
            "mi300_4",
            180,
            "cards_4",
            "tests/e2e/offline_inference/test_ming_flash_omni_expansion.py",
            (
                "test_text_to_text",
                "test_image_to_text",
                "test_audio_to_text",
                "test_video_to_text",
                "test_mixed_to_text",
                "test_text_to_audio",
                "test_image_to_audio",
            ),
            "artifacts/rocm-ming-flash-omni-weekly/**/*",
            "Expected exactly $${#nodes[@]} Ming-flash-omni offline ROCm nodes",
            "omni_ming_flash_omni_function",
            "Expected exactly seven executed Ming-flash-omni offline tests",
        ),
        "Qwen2.5-Omni expansion · 2-GPU": (
            "mi300_2",
            195,
            "cards_2",
            "tests/e2e/online_serving/test_qwen2_5_omni_expansion.py",
            _QWEN25_OMNI_NODES,
            "artifacts/rocm-qwen25-omni-weekly/**/*",
            "Expected exactly eight Qwen2.5-Omni weekly ROCm nodes",
            "omni_qwen2_5_omni_expansion",
            "Expected exactly eight executed Qwen2.5-Omni weekly tests",
        ),
    }

    assert group["group"] == "Omni E2E Weekly"
    assert "if" not in group
    assert [step["label"] for step in group["steps"]] == list(jobs)
    mimo_source = Path("tests/e2e/online_serving/test_mimo_audio_expansion.py").read_text(encoding="utf-8")
    assert "CI failed 8571" in mimo_source
    dependencies = yaml.safe_load(
        Path(".buildkite/common/ci_source_file_dependencies.yml").read_text(encoding="utf-8")
    )["source_file_dependencies"]
    for step in group["steps"]:
        pool, timeout, cards, filename, nodes, artifact, expected, dependency, execution = jobs[step["label"]]
        command = "\n".join(step["commands"])
        assert "if" not in step
        assert step["agent_pool"] == pool
        assert step["grade"] == "Blocking"
        assert step["depends_on"] == "amd-build"
        assert step["mirror_hardwares"] == ["amdproduction"]
        assert step["timeout_in_minutes"] == timeout
        assert step["source_file_dependencies"] == dependency
        assert step["artifact_paths"] == [artifact]
        assert f"slow and rocm and MI325 and omni and {cards}" in command
        assert "--run-level full_model" in command
        assert filename in command
        assert expected in command
        assert execution in command
        assert command.count("--shard-id=0 --num-shards=1") == 2
        assert "skipped != 0" in command
        assert "BUILDKITE_BUILD_CHECKOUT_PATH" in command
        for node in nodes:
            assert node in command
        assert filename in dependencies[dependency]
    mimo_command = "\n".join(_find_step("MiMo-Audio · 1-GPU", AMD_WEEKLY_PIPELINE)["commands"])
    assert "test_audio_to_text_audio_001" not in mimo_command
    assert "tests/e2e/online_serving/test_ming_flash_omni_expansion.py" not in weekly_text
    covo_deps = dependencies["omni_covo_audio_function"]
    for dependency in (
        "tests/e2e/online_serving/test_covo_audio_expansion.py",
        "tests/e2e/offline_inference/test_covo_audio_expansion.py",
        "vllm_omni/deploy/covo_audio.yaml",
        "vllm_omni/model_executor/models/covo_audio/",
        "vllm_omni/model_executor/stage_input_processors/covo_audio.py",
    ):
        assert dependency in covo_deps
    for test_file in (
        "tests/e2e/online_serving/test_covo_audio_expansion.py",
        "tests/e2e/offline_inference/test_covo_audio_expansion.py",
    ):
        covo_source = Path(test_file).read_text(encoding="utf-8")
        assert 'res={"cuda": "H100", "rocm": "MI325"}' in covo_source
        assert "num_cards=1" in covo_source
    qwen_deps = dependencies["omni_qwen2_5_omni_expansion"]
    for dependency in (
        "tests/e2e/offline_inference/test_qwen2_5_omni_expansion.py",
        "tests/assets/minicpmo_4_5/text_stream_number_16k.wav",
        "tests/assets/wan22_i2v/rabbit.png",
        "tests/conftest.py",
        "tests/helpers/assertions.py",
        "tests/helpers/client.py",
        "tests/helpers/fixtures/runtime.py",
        "tests/helpers/media.py",
        "tests/helpers/runtime.py",
        "tests/helpers/stage_config.py",
    ):
        assert dependency in qwen_deps
    qwen_step = _find_step("Qwen2.5-Omni expansion · 2-GPU", AMD_WEEKLY_PIPELINE)
    qwen_weekly = "\n".join(qwen_step["commands"])
    assert qwen_step["env"] == {
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    assert 'collection_status="$${PIPESTATUS[0]}"' in qwen_weekly
    assert "--deselect" not in qwen_weekly
    assert qwen_weekly.count("test_qwen2_5_omni_expansion.py::") == len(_QWEN25_OMNI_NODES)
    assert qwen_weekly.count("--run-level full_model") == 2
    merge_qwen = "\n".join(_find_step("Omni Model Test Qwen2-5-Omni", AMD_MERGE_PIPELINE)["commands"])
    assert len(re.findall(r"--run-level\s+['\"]?core_model['\"]?", merge_qwen)) == 2
    merge_text = AMD_MERGE_PIPELINE.read_text(encoding="utf-8")
    assert "Qwen2.5-Omni expansion · 2-GPU" not in merge_text
    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE, AMD_NIGHTLY_PIPELINE):
        text = pipeline_path.read_text(encoding="utf-8")
        for label in jobs:
            assert label not in text


_BAGEL_ONLINE_WEEKLY_JOBS = (
    (
        "Bagel online · 1-GPU",
        "mi300_1",
        "1",
        "Blocking",
        "rocm-bagel-online-weekly-1gpu",
        "slow and diffusion and rocm and MI300 and cards_1",
        (
            "tests/e2e/online_serving/test_bagel.py::test_bagel_text2img_online[omni_server0]",
            "tests/e2e/online_serving/test_bagel.py::test_bagel_img2img_online[omni_server0]",
            "tests/e2e/online_serving/test_bagel.py::"
            "test_bagel_image_edit_honors_explicit_size_two_stage[omni_server0]",
            "tests/e2e/online_serving/test_bagel.py::"
            "test_bagel_image_edit_floors_unaligned_size_two_stage[omni_server0]",
            "tests/e2e/online_serving/test_bagel_expansion.py::test_bagel[single_card_cpu_offload]",
            "tests/e2e/online_serving/test_bagel_expansion.py::test_bagel[single_card_teacache]",
            "tests/e2e/online_serving/test_bagel_expansion.py::test_bagel[single_card_cache_dit]",
            "tests/e2e/online_serving/test_bagel_expansion.py::test_bagel[single_card_layerwise_offload]",
        ),
    ),
    (
        "Bagel online · 2-GPU",
        "mi300_2",
        "2",
        "Blocking",
        "rocm-bagel-online-weekly-2gpu",
        "slow and diffusion and rocm and MI300 and cards_2",
        tuple(
            f"tests/e2e/online_serving/test_bagel_expansion.py::test_bagel[{case}]"
            for case in (
                "parallel_cfg_2",
                "parallel_hsdp_2",
                "sp_ring_2",
                "sp_ulysses_2",
                "tp_vae_patch_parallel_2",
            )
        ),
    ),
    (
        "Bagel multi-replica · 4-GPU",
        "mi300_4",
        "4",
        "Blocking",
        "rocm-bagel-multi-replica-weekly-4gpu",
        "slow and diffusion and rocm and MI300 and cards_4",
        (
            "tests/e2e/online_serving/test_bagel_multi_replicas.py::"
            "test_multi_stage_diffusion_uses_multi_replica_dit_stage[omni_server0]",
        ),
    ),
)


def test_bagel_online_weekly_has_exact_rocm_owners() -> None:
    def flatten_paths(items: list) -> set[str]:
        paths: set[str] = set()
        for item in items:
            if isinstance(item, list):
                paths.update(flatten_paths(item))
            else:
                paths.add(item)
        return paths

    dependencies = _load_yaml(AMD_SOURCE_DEPENDENCIES)["source_file_dependencies"]
    runner = ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh"
    for label, agent_pool, expected_gpus, grade, artifact_name, marker, nodes in _BAGEL_ONLINE_WEEKLY_JOBS:
        step = _find_step(label, AMD_WEEKLY_PIPELINE)
        assert step["grade"] == grade
        assert step["agent_pool"] == agent_pool
        assert step["depends_on"] == "amd-build"
        assert step["mirror_hardwares"] == ["amdproduction"]
        assert step["timeout_in_minutes"] == 300
        assert step["source_file_dependencies"] == ["diffusion_bagel_weekly", "rocm_diffusion_nightly_runner"]
        assert step["env"] == {
            "VLLM_ROCM_USE_AITER": "0",
            "DIFFUSION_ATTENTION_BACKEND": "TORCH_SDPA",
        }
        assert step["artifact_paths"] == [f"artifacts/{artifact_name}/**/*"]
        assert "retry" not in step
        assert len(step["commands"]) == 1
        tokens = split(step["commands"][0])
        runner_index = tokens.index(runner)
        args = tokens[runner_index + 1 :]
        assert args[:4] == [expected_gpus, str(len(nodes)), "285m", artifact_name]
        marker_index = args.index("-m")
        assert tuple(args[4:marker_index]) == nodes
        assert args[marker_index + 1] == marker
        for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE, AMD_NIGHTLY_PIPELINE):
            assert label not in pipeline_path.read_text(encoding="utf-8")

    bagel_deps = flatten_paths(dependencies["diffusion_bagel_weekly"])
    assert {
        "tests/e2e/online_serving/test_bagel.py",
        "tests/e2e/online_serving/test_bagel_expansion.py",
        "tests/e2e/online_serving/test_bagel_multi_replicas.py",
        "tests/conftest.py",
        "tests/helpers/client.py",
        "tests/helpers/fixtures/runtime.py",
        "tests/helpers/runtime.py",
        "tests/helpers/stage_config.py",
        "vllm_omni/config/stage_config.py",
        "vllm_omni/deploy/bagel.yaml",
        "vllm_omni/diffusion/stage_diffusion_client.py",
        "vllm_omni/diffusion/stage_diffusion_proc.py",
        "vllm_omni/diffusion/models/bagel/",
        "vllm_omni/diffusion/worker/diffusion_worker.py",
        "vllm_omni/engine/async_omni_engine.py",
        "vllm_omni/engine/orchestrator.py",
        "vllm_omni/engine/stage_engine_core_proc.py",
        "vllm_omni/engine/stage_init_deadline.py",
        "vllm_omni/engine/stage_init_utils.py",
        "vllm_omni/engine/stage_pool.py",
        "vllm_omni/engine/stage_runtime.py",
        "vllm_omni/entrypoints/async_omni.py",
        "vllm_omni/model_executor/models/bagel/",
        "vllm_omni/model_executor/stage_input_processors/bagel.py",
        "vllm_omni/model_extras/bagel.py",
        "vllm_omni/worker/base.py",
    } <= bagel_deps
    source = Path("tests/e2e/online_serving/test_bagel.py").read_text(encoding="utf-8")
    params_source = source.split("test_params =", maxsplit=1)[1].split("def _build_text2img_messages", maxsplit=1)[0]
    assert "stage_init_timeout=2400" in params_source
    assert "init_timeout=2700" in params_source
    assert "stage_init_timeout=1800" not in params_source
    assert "init_timeout=2100" not in params_source
    assert source.count('@hardware_test(res={"cuda": "H100", "rocm": "MI300"})') >= 4
    expansion = Path("tests/e2e/online_serving/test_bagel_expansion.py").read_text(encoding="utf-8")
    assert 'hardware_marks(res={"cuda": "H100", "rocm": "MI300"})' in expansion
    assert expansion.count('hardware_marks(res={"cuda": "H100", "rocm": "MI300"}, num_cards=2)') == 2
    assert "BAGEL_COLD_STAGE_INIT_TIMEOUT_S = 1200" in expansion
    assert "BAGEL_COLD_INIT_TIMEOUT_S = 1800" in expansion
    assert expansion.count("stage_init_timeout=BAGEL_COLD_STAGE_INIT_TIMEOUT_S") == 9
    assert expansion.count("init_timeout=BAGEL_COLD_INIT_TIMEOUT_S") == 9
    multi_replica = Path("tests/e2e/online_serving/test_bagel_multi_replicas.py").read_text(encoding="utf-8")
    assert '@hardware_test(res={"cuda": "H100", "rocm": "MI300"}, num_cards=4)' in multi_replica
    assert "stage_init_timeout=1800" in multi_replica
    assert "init_timeout=2400" in multi_replica


_BAGEL_OFFLINE_WEEKLY_NODES = (
    "tests/e2e/offline_inference/test_bagel.py::test_bagel_text2text[omni_runner0]",
    "tests/e2e/offline_inference/test_bagel.py::test_bagel_img2text[omni_runner0]",
    "tests/e2e/offline_inference/test_bagel_expansion.py::test_bagel_lora_scale_and_deactivation[omni_runner0]",
)


def test_bagel_weekly_covers_shared_offline_rocm_nodes() -> None:
    def flatten_paths(items: list) -> set[str]:
        paths: set[str] = set()
        for item in items:
            if isinstance(item, list):
                paths.update(flatten_paths(item))
            else:
                paths.add(item)
        return paths

    step = _find_step("Bagel offline shared · 1-GPU", AMD_WEEKLY_PIPELINE)
    command = "\n".join(step["commands"])
    dependencies = _load_yaml(AMD_SOURCE_DEPENDENCIES)["source_file_dependencies"]

    assert step["grade"] == "Blocking"
    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["timeout_in_minutes"] == 180
    assert step["source_file_dependencies"] == "diffusion_bagel_offline_weekly"
    assert step["artifact_paths"] == ["artifacts/rocm-bagel-offline-weekly/**/*"]
    assert "slow and diffusion and rocm and MI300 and cards_1" in command
    assert "--run-level full_model" in command
    assert "timeout --signal=TERM --kill-after=2m 165m" in command
    assert "Expected exactly three shared offline Bagel ROCm nodes" in command
    assert "Expected exactly three executed shared offline Bagel tests" in command
    assert "collection_status=$$?" in command
    assert 'exit "$$collection_status"' in command
    assert "skipped != 0" in command
    for node in _BAGEL_OFFLINE_WEEKLY_NODES:
        assert node in command

    bagel_deps = flatten_paths(dependencies["diffusion_bagel_offline_weekly"])
    assert {
        "tests/e2e/offline_inference/test_bagel.py",
        "tests/e2e/offline_inference/test_bagel_expansion.py",
        "tests/conftest.py",
        "tests/helpers/fixtures/runtime.py",
        "tests/helpers/runtime.py",
        "tests/helpers/stage_config.py",
        "vllm_omni/deploy/bagel.yaml",
        "vllm_omni/diffusion/lora/",
        "vllm_omni/diffusion/models/bagel/",
        "vllm_omni/lora/",
        "vllm_omni/model_executor/models/bagel/",
    } <= bagel_deps

    source_by_test = {
        "test_bagel_text2text": Path("tests/e2e/offline_inference/test_bagel.py"),
        "test_bagel_img2text": Path("tests/e2e/offline_inference/test_bagel.py"),
        "test_bagel_lora_scale_and_deactivation": Path("tests/e2e/offline_inference/test_bagel_expansion.py"),
    }
    for test_name, source_path in source_by_test.items():
        source = source_path.read_text(encoding="utf-8")
        marks = source.split(f"def {test_name}", maxsplit=1)[0].rsplit("\n\n", maxsplit=1)[-1]
        assert '@hardware_test(res={"cuda": "H100", "rocm": "MI300"})' in marks
        runner_param = source.split("_OMNI_RUNNER_PARAM =", maxsplit=1)[1].split("\n)", maxsplit=1)[0]
        assert '"stage_init_timeout": 2400' in runner_param
        assert '"init_timeout": 2700' in runner_param
        assert '"stage_init_timeout": 1800' not in runner_param
        assert '"init_timeout": 2100' not in runner_param

    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE, AMD_NIGHTLY_PIPELINE):
        assert "Bagel offline shared · 1-GPU" not in pipeline_path.read_text(encoding="utf-8")


_QWEN_IMAGE_EDIT_ONLINE_1GPU_NODES = (
    "tests/e2e/online_serving/test_qwen_image_edit.py::test_single_image_to_image_001[default]",
    "tests/e2e/online_serving/test_qwen_image_edit.py::test_multi_images_to_image_001[default]",
    "tests/e2e/online_serving/test_qwen_image_edit.py::test_different_sizes_001[default]",
    "tests/e2e/online_serving/test_qwen_image_edit_expansion.py::test_qwen_image_edit_2511_single_image[cpu_offload]",
    "tests/e2e/online_serving/test_qwen_image_edit_expansion.py::"
    "test_qwen_image_edit_2511_single_image[single_card_001]",
    "tests/e2e/online_serving/test_qwen_image_edit_expansion.py::test_qwen_image_edit_2511_two_images[cpu_offload]",
    "tests/e2e/online_serving/test_qwen_image_edit_expansion.py::test_qwen_image_edit_2511_two_images[single_card_001]",
    "tests/e2e/online_serving/test_qwen_image_layered.py::test_single_image_to_image_001[default]",
    "tests/e2e/online_serving/test_qwen_image_layered_expansion.py::test_feature[cpu_offload]",
    "tests/e2e/online_serving/test_qwen_image_layered_expansion.py::"
    "test_layered_output_image_count[layers_guard_001_layers2]",
    "tests/e2e/online_serving/test_qwen_image_layered_expansion.py::test_empty_prompt[prompt_001]",
)
_QWEN_IMAGE_EDIT_ACCURACY_NODES = (
    "tests/e2e/accuracy/test_qwen_image_edit.py::test_qwen_image_edit_single_matches_diffusers",
    "tests/e2e/accuracy/test_qwen_image_edit.py::test_qwen_image_edit_2511_matches_diffusers_pixelwise",
    "tests/e2e/accuracy/test_qwen_image_layered.py::test_qwen_image_layered_matches_diffusers",
)
_QWEN_IMAGE_EDIT_ONLINE_2GPU_NODES = (
    *(
        f"tests/e2e/online_serving/test_qwen_image_edit_expansion.py::"
        f"test_qwen_image_edit_2511_single_image[parallel_{index:03d}]"
        for index in range(1, 6)
    ),
    *(
        f"tests/e2e/online_serving/test_qwen_image_edit_expansion.py::"
        f"test_qwen_image_edit_2511_two_images[parallel_{index:03d}]"
        for index in range(1, 6)
    ),
    "tests/e2e/online_serving/test_qwen_image_layered_expansion.py::test_feature[sp_001]",
    "tests/e2e/online_serving/test_qwen_image_layered_expansion.py::test_feature[cfg_parallel_001]",
    "tests/e2e/online_serving/test_qwen_image_layered_expansion.py::test_feature[parallel_hsdp]",
)
_QWEN_IMAGE_MERGED_LORA_NODE = (
    "tests/e2e/features/rlhf_test/test_qwen_image_merged_lora.py::"
    "test_qwen_image_merged_lora_changes_and_restores_generation"
)
_QWEN_IMAGE_AUTOROUND_NODES = (
    "tests/e2e/offline_inference/test_qwen_image_autoround_w4a16_expansion.py::test_qwen_image_autoround_w4a16_load",
    "tests/e2e/offline_inference/test_qwen_image_autoround_w4a16_expansion.py::"
    "test_qwen_image_autoround_w4a16_generate",
)
_QWEN_IMAGE_WEEKLY_JOBS = (
    (
        "Qwen-Image Edit and Layered online · 1-GPU",
        "mi300_1",
        "1",
        "11",
        "285m",
        300,
        "rocm-qwen-image-edit-layered-online-weekly",
        "slow and diffusion and rocm and MI325 and cards_1",
        "full_model",
        "diffusion_qwen_image_edit_weekly",
        _QWEN_IMAGE_EDIT_ONLINE_1GPU_NODES,
    ),
    (
        "Qwen-Image Edit and Layered accuracy · 1-GPU",
        "mi300_1",
        "1",
        "3",
        "285m",
        300,
        "rocm-qwen-image-edit-layered-accuracy-weekly",
        "slow and diffusion and rocm and MI325 and cards_1",
        "full_model",
        "diffusion_qwen_image_edit_weekly",
        _QWEN_IMAGE_EDIT_ACCURACY_NODES,
    ),
    (
        "Qwen-Image Edit and Layered online · 2-GPU",
        "mi300_2",
        "2",
        "13",
        "285m",
        300,
        "rocm-qwen-image-edit-layered-2gpu-weekly",
        "slow and diffusion and rocm and MI325 and cards_2",
        "full_model",
        "diffusion_qwen_image_edit_weekly",
        _QWEN_IMAGE_EDIT_ONLINE_2GPU_NODES,
    ),
    (
        "Qwen-Image merged LoRA · 1-GPU",
        "mi300_1",
        "1",
        "1",
        "105m",
        120,
        "rocm-qwen-image-merged-lora-weekly",
        "slow and diffusion and rocm and MI325 and cards_1",
        "core_model",
        "diffusion_qwen_image_function",
        (_QWEN_IMAGE_MERGED_LORA_NODE,),
    ),
    (
        "Qwen-Image AutoRound W4A16 · 1-GPU",
        "mi300_1",
        "1",
        "2",
        "285m",
        300,
        "rocm-qwen-image-autoround-weekly",
        "slow and diffusion and rocm and MI325 and cards_1",
        "full_model",
        "diffusion_qwen_image_autoround_weekly",
        _QWEN_IMAGE_AUTOROUND_NODES,
    ),
)


def test_qwen_image_weekly_jobs_are_exact_blocking_owners() -> None:
    def flatten_paths(items: list) -> set[str]:
        paths: set[str] = set()
        for item in items:
            if isinstance(item, list):
                paths.update(flatten_paths(item))
            else:
                paths.add(item)
        return paths

    runner = ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh"
    weekly_group = _find_group("Diffusion E2E Weekly", AMD_WEEKLY_PIPELINE)
    labels = {job[0] for job in _QWEN_IMAGE_WEEKLY_JOBS}
    assert len([step for step in weekly_group["steps"] if step["label"] in labels]) == len(labels)

    for (
        label,
        agent_pool,
        expected_gpus,
        expected_tests,
        run_timeout,
        step_timeout,
        artifact_name,
        marker,
        run_level,
        dependency_key,
        nodes,
    ) in _QWEN_IMAGE_WEEKLY_JOBS:
        step = _find_step(label, AMD_WEEKLY_PIPELINE)
        assert step["grade"] == "Blocking"
        assert step["agent_pool"] == agent_pool
        assert step["depends_on"] == "amd-build"
        assert step["mirror_hardwares"] == ["amdproduction"]
        assert step["timeout_in_minutes"] == step_timeout
        assert step["source_file_dependencies"] == [dependency_key, runner]
        assert step["env"]["VLLM_ROCM_USE_AITER"] == "0"
        assert step["env"]["DIFFUSION_ATTENTION_BACKEND"] == "TORCH_SDPA"
        assert step["env"].get("ROCM_DIFFUSION_RUN_LEVEL", "full_model") == run_level
        assert step["artifact_paths"] == [f"artifacts/{artifact_name}/**/*"]
        assert "retry" not in step

        command = next(command for command in step["commands"] if runner in command)
        tokens = [token for token in split(command) if token.strip()]
        runner_index = tokens.index(runner)
        args = tokens[runner_index + 1 :]
        assert args[:4] == [expected_gpus, expected_tests, run_timeout, artifact_name]
        marker_index = args.index("-m")
        assert args[marker_index + 1] == marker
        assert tuple(args[4:marker_index]) == nodes

        for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE, AMD_NIGHTLY_PIPELINE):
            assert label not in pipeline_path.read_text(encoding="utf-8")

    dependencies = yaml.safe_load(AMD_SOURCE_DEPENDENCIES.read_text(encoding="utf-8"))["source_file_dependencies"]
    dependency_paths = flatten_paths(dependencies["diffusion_qwen_image_edit_weekly"])
    assert {
        "vllm_omni/diffusion/models/qwen_image/",
        "vllm_omni/config/",
        "vllm_omni/diffusion/cache/",
        "vllm_omni/diffusion/distributed/",
        "vllm_omni/diffusion/offloader/",
        "tests/e2e/online_serving/test_qwen_image_edit.py",
        "tests/e2e/online_serving/test_qwen_image_edit_expansion.py",
        "tests/e2e/online_serving/test_qwen_image_layered.py",
        "tests/e2e/online_serving/test_qwen_image_layered_expansion.py",
        "tests/e2e/accuracy/test_qwen_image_edit.py",
        "tests/e2e/accuracy/test_qwen_image_layered.py",
        "tests/assets/qwen_image_edit/",
    } <= dependency_paths

    autoround_dependency_paths = flatten_paths(dependencies["diffusion_qwen_image_autoround_weekly"])
    assert {
        "vllm_omni/diffusion/models/qwen_image/",
        "vllm_omni/config/",
        "vllm_omni/diffusion/offloader/",
        "vllm_omni/diffusion/model_loader/",
        "vllm_omni/engine/stage_init_utils.py",
        "vllm_omni/quantization/",
        "tests/e2e/offline_inference/test_qwen_image_autoround_w4a16_expansion.py",
    } <= autoround_dependency_paths

    online_mark = 'hardware_marks(res={"cuda": "H100", "rocm": "MI325"})'
    parallel_mark = 'hardware_marks(res={"cuda": "H100", "rocm": "MI325"}, num_cards=2)'
    hardware_mark = '@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, num_cards=1)'
    assert online_mark in Path("tests/e2e/online_serving/test_qwen_image_edit.py").read_text(encoding="utf-8")
    assert online_mark in Path("tests/e2e/online_serving/test_qwen_image_layered.py").read_text(encoding="utf-8")
    for source_path in (
        "tests/e2e/online_serving/test_qwen_image_edit_expansion.py",
        "tests/e2e/online_serving/test_qwen_image_layered_expansion.py",
    ):
        source = Path(source_path).read_text(encoding="utf-8")
        assert online_mark in source
        assert parallel_mark in source
    assert Path("tests/e2e/accuracy/test_qwen_image_edit.py").read_text(encoding="utf-8").count(hardware_mark) == 2
    assert hardware_mark in Path("tests/e2e/accuracy/test_qwen_image_layered.py").read_text(encoding="utf-8")
    assert hardware_mark in Path("tests/e2e/features/rlhf_test/test_qwen_image_merged_lora.py").read_text(
        encoding="utf-8"
    )
    autoround_source = Path("tests/e2e/offline_inference/test_qwen_image_autoround_w4a16_expansion.py").read_text(
        encoding="utf-8"
    )
    assert autoround_source.count('@hardware_test(res={"cuda": ["L4", "B200"], "rocm": "MI325"})') == len(
        _QWEN_IMAGE_AUTOROUND_NODES
    )
    autoround_step = _find_step("Qwen-Image AutoRound W4A16 · 1-GPU", AMD_WEEKLY_PIPELINE)
    assert autoround_step["commands"][0].startswith("export QWEN_IMAGE_AUTOROUND_ARTIFACT_DIR=")


_LONGCAT_WEEKLY_1GPU_NODES = (
    "tests/e2e/online_serving/test_longcat_image_expansion.py::test_longcat_image[default]",
    "tests/e2e/online_serving/test_longcat_image_expansion.py::test_longcat_image[single_card_001]",
    "tests/e2e/online_serving/test_longcat_image_edit_expansion.py::test_longcat_image_edit[default]",
    "tests/e2e/online_serving/test_longcat_image_edit_expansion.py::test_longcat_image_edit[single_card_001]",
)
_LONGCAT_WEEKLY_2GPU_NODES = (
    "tests/e2e/online_serving/test_longcat_image_expansion.py::test_longcat_image[parallel_001]",
    "tests/e2e/online_serving/test_longcat_image_edit_expansion.py::test_longcat_image_edit[parallel_001]",
)
_BOOGU_WEEKLY_1GPU_NODES = (
    "tests/e2e/online_serving/test_boogu_image.py::test_text_to_image_001[default]",
    "tests/e2e/online_serving/test_boogu_image.py::test_batch_001[default]",
    "tests/e2e/online_serving/test_boogu_image_edit.py::test_single_image_to_image_001[edit]",
    "tests/e2e/online_serving/test_boogu_image_edit.py::test_single_image_to_image_001[edit-turbo-hotfix-1k]",
    "tests/e2e/online_serving/test_boogu_image_edit.py::test_double_guidance_001[default]",
    "tests/e2e/online_serving/test_boogu_image_edit.py::test_images_edits_endpoint_001[edit]",
    "tests/e2e/online_serving/test_boogu_image_edit.py::test_images_edits_endpoint_001[edit-turbo-hotfix-1k]",
    "tests/e2e/online_serving/test_boogu_image_edit.py::test_images_edits_endpoint_double_guidance_001[default]",
    "tests/e2e/online_serving/test_boogu_image_expansion.py::test_non_square_resolution[default]",
    "tests/e2e/online_serving/test_boogu_image_expansion.py::test_non_square_resolution[vae_slicing_tiling]",
    "tests/e2e/online_serving/test_boogu_image_expansion.py::test_cfg_off[default]",
    "tests/e2e/online_serving/test_boogu_image_expansion.py::test_cfg_off[vae_slicing_tiling]",
    "tests/e2e/online_serving/test_boogu_image_expansion.py::test_high_resolution[default]",
    "tests/e2e/online_serving/test_boogu_image_expansion.py::test_high_resolution[vae_slicing_tiling]",
    "tests/e2e/online_serving/test_boogu_image_edit_expansion.py::test_image_only_guidance[default]",
    "tests/e2e/online_serving/test_boogu_image_edit_expansion.py::test_align_res_output_size[edit]",
    "tests/e2e/online_serving/test_boogu_image_edit_expansion.py::test_align_res_output_size[edit-turbo-hotfix-1k]",
)
_BOOGU_WEEKLY_2GPU_NODES = (
    "tests/e2e/online_serving/test_boogu_image_expansion.py::test_non_square_resolution[cfg_parallel_2]",
    "tests/e2e/online_serving/test_boogu_image_expansion.py::test_cfg_off[cfg_parallel_2]",
    "tests/e2e/online_serving/test_boogu_image_expansion.py::test_high_resolution[cfg_parallel_2]",
    "tests/e2e/online_serving/test_boogu_image_edit_expansion.py::test_image_only_guidance[cfg_parallel_2]",
    "tests/e2e/online_serving/test_boogu_image_edit_expansion.py::"
    "test_double_guidance_cfg_parallel[cfg_parallel_2_round_robin]",
    "tests/e2e/online_serving/test_boogu_image_edit_expansion.py::"
    "test_cfg_off_on_cfg_parallel_server[cfg_parallel_2_cfg_off]",
)
_BOOGU_WEEKLY_3RANK_NODES = (
    "tests/e2e/online_serving/test_boogu_image_edit_expansion.py::"
    "test_double_guidance_cfg_parallel[cfg_parallel_3_full]",
)
_FLUX_WEEKLY_1GPU_NODES = (
    *(
        f"tests/e2e/online_serving/test_flux_2_dev_expansion.py::{test_name}[{case}]"
        for test_name in ("test_flux_2_dev", "test_flux_2_dev_batched_chat_completions")
        for case in ("cpu_offload", "layerwise_offload")
    ),
    "tests/e2e/offline_inference/test_flux1_schnell_expansion.py::test_flux_schnell_text_to_image",
)
_FLUX_WEEKLY_2GPU_NODES = (
    *(
        f"tests/e2e/online_serving/test_flux_2_dev_expansion.py::{test_name}[{case}]"
        for test_name in ("test_flux_2_dev", "test_flux_2_dev_batched_chat_completions")
        for case in ("parallel_cfg_2", "ulysses_2", "ring_2", "vae_patch_parallel_2")
    ),
    "tests/e2e/offline_inference/test_flux1_kontext_expansion.py::test_flux_kontext_text_to_image",
    "tests/e2e/offline_inference/test_flux1_kontext_expansion.py::test_flux_kontext_image_edit",
)
_KREA2_WEEKLY_1GPU_NODES = (
    "tests/e2e/online_serving/test_krea2_expansion.py::test_krea2[single_card_basic]",
    "tests/e2e/online_serving/test_krea2_expansion.py::test_krea2[single_card_layerwise_offload]",
    "tests/e2e/online_serving/test_krea2_expansion.py::test_krea2_lora[single_card_lora]",
    "tests/e2e/offline_inference/test_krea2_expansion.py::test_krea2_text_to_image_001",
    "tests/e2e/offline_inference/test_krea2_expansion.py::test_krea2_layerwise_offload",
    "tests/e2e/offline_inference/test_krea2_expansion.py::test_krea2_cache_dit",
    "tests/e2e/offline_inference/test_krea2_expansion.py::test_krea2_lora",
)
_KREA2_WEEKLY_2GPU_NODES = (
    "tests/e2e/offline_inference/test_krea2_expansion.py::test_krea2_hsdp",
    "tests/e2e/offline_inference/test_krea2_expansion.py::test_krea2_vae_patch_parallel",
)
_LTX_WEEKLY_1GPU_PATHS = (
    "tests/e2e/online_serving/test_ltx.py",
    "tests/e2e/online_serving/test_ltx25.py",
    "tests/e2e/online_serving/test_ltx25_audio.py",
    "tests/e2e/offline_inference/test_ltx25_audio.py",
    "tests/e2e/accuracy/ltx/test_ltx_official_similarity.py",
    "tests/e2e/accuracy/ltx/test_ltx25_official_similarity.py",
)
_LTX_WEEKLY_FUNCTIONAL_PATHS = _LTX_WEEKLY_1GPU_PATHS[:4]
_LTX_LEGACY_ACCURACY_NODES = (
    "tests/e2e/accuracy/ltx/test_ltx_official_similarity.py::test_ltx_matches_official[ltx23_distilled_i2v]",
    "tests/e2e/accuracy/ltx/test_ltx_official_similarity.py::test_ltx_matches_official[ltx2_two_stage_layer_fused_t2v]",
    "tests/e2e/accuracy/ltx/test_ltx_official_similarity.py::test_ltx_matches_official[ltx23_two_stage_layer_fused_i2v]",
)
_LTX25_WEEKLY_DISTILLED_ACCURACY_NODES = (
    "tests/e2e/accuracy/ltx/test_ltx25_official_similarity.py::test_ltx25_distilled_two_stage_matches_official",
)
_LTX25_WEEKLY_FULL_ONE_STAGE_ACCURACY_NODES = (
    "tests/e2e/accuracy/ltx/test_ltx25_official_similarity.py::test_ltx25_full_matches_official[full_one_stage-t2v]",
    "tests/e2e/accuracy/ltx/test_ltx25_official_similarity.py::test_ltx25_full_matches_official[full_one_stage-i2v]",
)
_LTX25_WEEKLY_FULL_TWO_STAGE_ACCURACY_NODES = (
    "tests/e2e/accuracy/ltx/test_ltx25_official_similarity.py::test_ltx25_full_matches_official[full_two_stage-t2v]",
    "tests/e2e/accuracy/ltx/test_ltx25_official_similarity.py::test_ltx25_full_matches_official[full_two_stage-i2v]",
)
_LTX25_WEEKLY_T2A_ACCURACY_NODES = (
    "tests/e2e/accuracy/ltx/test_ltx25_official_similarity.py::test_ltx25_t2a_matches_official",
)
_AMD_DIFFUSION_PARITY_WEEKLY_JOBS = (
    (
        "LongCat online · 1-GPU",
        "mi300_1",
        "1",
        "rocm-longcat-weekly-1gpu",
        "slow and diffusion and rocm and MI325 and cards_1",
        "diffusion_longcat_weekly",
        _LONGCAT_WEEKLY_1GPU_NODES,
    ),
    (
        "LongCat online · 2-GPU",
        "mi300_2",
        "2",
        "rocm-longcat-weekly-2gpu",
        "slow and diffusion and rocm and MI325 and cards_2",
        "diffusion_longcat_weekly",
        _LONGCAT_WEEKLY_2GPU_NODES,
    ),
    (
        "Boogu online · 1-GPU",
        "mi300_1",
        "1",
        "rocm-boogu-weekly-1gpu",
        "slow and diffusion and rocm and MI325 and cards_1",
        "diffusion_boogu_weekly",
        _BOOGU_WEEKLY_1GPU_NODES,
    ),
    (
        "Boogu online · 2-GPU",
        "mi300_2",
        "2",
        "rocm-boogu-weekly-2gpu",
        "slow and diffusion and rocm and MI325 and cards_2",
        "diffusion_boogu_weekly",
        _BOOGU_WEEKLY_2GPU_NODES,
    ),
    (
        "Boogu Edit CFG · 3-rank on 4-GPU",
        "mi300_4",
        "4",
        "rocm-boogu-edit-cfg-weekly-3rank",
        "slow and diffusion and rocm and MI325 and cards_3",
        "diffusion_boogu_weekly",
        _BOOGU_WEEKLY_3RANK_NODES,
    ),
    (
        "Flux online and offline · 1-GPU",
        "mi300_1",
        "1",
        "rocm-flux-weekly-1gpu",
        "slow and diffusion and rocm and MI325 and cards_1",
        "diffusion_flux_weekly",
        _FLUX_WEEKLY_1GPU_NODES,
    ),
    (
        "Flux online and offline · 2-GPU",
        "mi300_2",
        "2",
        "rocm-flux-weekly-2gpu",
        "slow and diffusion and rocm and MI325 and cards_2",
        "diffusion_flux_weekly",
        _FLUX_WEEKLY_2GPU_NODES,
    ),
    (
        "Krea2 online and offline · 1-GPU",
        "mi300_1",
        "1",
        "rocm-krea2-weekly-1gpu",
        "slow and diffusion and rocm and MI325 and cards_1",
        "diffusion_krea2_weekly",
        _KREA2_WEEKLY_1GPU_NODES,
    ),
    (
        "Krea2 offline · 2-GPU",
        "mi300_2",
        "2",
        "rocm-krea2-weekly-2gpu",
        "slow and diffusion and rocm and MI325 and cards_2",
        "diffusion_krea2_weekly",
        _KREA2_WEEKLY_2GPU_NODES,
    ),
)
_AMD_DIFFUSION_PARITY_WEEKLY_LABELS = {job[0] for job in _AMD_DIFFUSION_PARITY_WEEKLY_JOBS}


def test_longcat_boogu_flux_krea2_weekly_jobs_are_exact_blocking_rocm_owners() -> None:
    def flatten_paths(items: list) -> set[str]:
        paths: set[str] = set()
        for item in items:
            if isinstance(item, list):
                paths.update(flatten_paths(item))
            else:
                paths.add(item)
        return paths

    runner = ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh"
    runner_dependency = "rocm_diffusion_nightly_runner"
    weekly_group = _find_group("Diffusion E2E Weekly", AMD_WEEKLY_PIPELINE)
    matching_steps = [step for step in weekly_group["steps"] if step["label"] in _AMD_DIFFUSION_PARITY_WEEKLY_LABELS]
    assert len(matching_steps) == len(_AMD_DIFFUSION_PARITY_WEEKLY_JOBS)

    for (
        label,
        agent_pool,
        expected_gpus,
        artifact_name,
        marker,
        dependency_key,
        nodes,
    ) in _AMD_DIFFUSION_PARITY_WEEKLY_JOBS:
        step = _find_step(label, AMD_WEEKLY_PIPELINE)
        assert step["grade"] == "Blocking"
        assert step["agent_pool"] == agent_pool
        assert step["depends_on"] == "amd-build"
        assert step["mirror_hardwares"] == ["amdproduction"]
        assert step["timeout_in_minutes"] == 300
        assert step["source_file_dependencies"] == [dependency_key, runner_dependency]
        # test_prewarm_hf_weights.py owns the weight prewarm list.
        env = {k: v for k, v in step["env"].items() if k != "VLLM_CI_PREWARM_HF_MODELS"}
        assert env == {
            "VLLM_ROCM_USE_AITER": "0",
            "DIFFUSION_ATTENTION_BACKEND": "TORCH_SDPA",
        }
        assert step["artifact_paths"] == [f"artifacts/{artifact_name}/**/*"]
        assert "retry" not in step

        assert len(step["commands"]) == 1
        tokens = [token for token in split(step["commands"][0]) if token.strip()]
        runner_index = tokens.index(runner)
        args = tokens[runner_index + 1 :]
        assert args[:4] == [expected_gpus, str(len(nodes)), "285m", artifact_name]
        marker_index = args.index("-m")
        assert args[marker_index + 1] == marker
        assert tuple(args[4:marker_index]) == nodes

        for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE, AMD_NIGHTLY_PIPELINE):
            assert label not in pipeline_path.read_text(encoding="utf-8")

    dependencies = yaml.safe_load(AMD_SOURCE_DEPENDENCIES.read_text(encoding="utf-8"))["source_file_dependencies"]
    dependency_contracts = {
        "diffusion_longcat_weekly": {
            "vllm_omni/diffusion/models/longcat_image/",
            "tests/e2e/online_serving/test_longcat_image_expansion.py",
            "tests/e2e/online_serving/test_longcat_image_edit_expansion.py",
        },
        "diffusion_boogu_weekly": {
            "vllm_omni/diffusion/models/boogu_image/",
            "tests/e2e/online_serving/test_boogu_image.py",
            "tests/e2e/online_serving/test_boogu_image_edit.py",
            "tests/e2e/online_serving/test_boogu_image_expansion.py",
            "tests/e2e/online_serving/test_boogu_image_edit_expansion.py",
        },
        "diffusion_flux_weekly": {
            "vllm_omni/diffusion/models/flux/",
            "vllm_omni/diffusion/models/flux2/",
            "tests/e2e/online_serving/test_flux_2_dev_expansion.py",
            "tests/e2e/offline_inference/test_flux1_schnell_expansion.py",
            "tests/e2e/offline_inference/test_flux1_kontext_expansion.py",
        },
        "diffusion_krea2_weekly": {
            "vllm_omni/diffusion/models/krea2/",
            "vllm_omni/diffusion/lora/",
            "vllm_omni/lora/",
            "tests/e2e/online_serving/test_krea2_expansion.py",
            "tests/e2e/offline_inference/test_krea2_expansion.py",
        },
    }
    for dependency_key, required_paths in dependency_contracts.items():
        assert required_paths <= flatten_paths(dependencies[dependency_key])
    assert {runner, ".buildkite/amd/scripts/assert-pytest-collection.sh"} <= flatten_paths(
        dependencies[runner_dependency]
    )

    single_mark = 'hardware_marks(res={"cuda": "H100", "rocm": "MI325"})'
    parallel_2_mark = 'hardware_marks(res={"cuda": "H100", "rocm": "MI325"}, num_cards=2)'
    parallel_3_mark = 'hardware_marks(res={"cuda": "H100", "rocm": "MI325"}, num_cards=3)'
    for source_path in (
        "tests/e2e/online_serving/test_longcat_image_expansion.py",
        "tests/e2e/online_serving/test_longcat_image_edit_expansion.py",
        "tests/e2e/online_serving/test_boogu_image_expansion.py",
        "tests/e2e/online_serving/test_flux_2_dev_expansion.py",
    ):
        source = Path(source_path).read_text(encoding="utf-8")
        assert single_mark in source
        assert parallel_2_mark in source
    for source_path in (
        "tests/e2e/online_serving/test_boogu_image.py",
        "tests/e2e/online_serving/test_boogu_image_edit.py",
        "tests/e2e/online_serving/test_krea2_expansion.py",
    ):
        assert single_mark in Path(source_path).read_text(encoding="utf-8")
    boogu_edit_source = Path("tests/e2e/online_serving/test_boogu_image_edit_expansion.py").read_text(encoding="utf-8")
    assert single_mark in boogu_edit_source
    assert parallel_2_mark in boogu_edit_source
    assert parallel_3_mark in boogu_edit_source

    flux_schnell_source = Path("tests/e2e/offline_inference/test_flux1_schnell_expansion.py").read_text(
        encoding="utf-8"
    )
    assert '@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, num_cards=1)' in flux_schnell_source
    flux_kontext_source = Path("tests/e2e/offline_inference/test_flux1_kontext_expansion.py").read_text(
        encoding="utf-8"
    )
    assert flux_kontext_source.count('@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, num_cards=2)') == 2
    krea2_offline_source = Path("tests/e2e/offline_inference/test_krea2_expansion.py").read_text(encoding="utf-8")
    assert krea2_offline_source.count('@hardware_test(res={"cuda": "H100", "rocm": "MI325"})') == 4
    assert krea2_offline_source.count('@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, num_cards=2)') == 2


def test_ltx_weekly_jobs_are_exact_blocking_rocm_owners_and_ready_qualifies_na3d() -> None:
    runner = ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh"
    jobs = (
        (
            "LTX functional · 1-GPU",
            "mi300_1",
            120,
            "1",
            "9",
            "105m",
            "rocm-ltx-functional-weekly-1gpu",
            _LTX_WEEKLY_FUNCTIONAL_PATHS,
            "slow and diffusion and rocm and MI325 and cards_1",
        ),
        (
            "LTX legacy · LTX-2.3 distilled I2V · 1-GPU",
            "mi300_1",
            120,
            "1",
            "1",
            "105m",
            "rocm-ltx23-distilled-i2v-accuracy-weekly-1gpu",
            (_LTX_LEGACY_ACCURACY_NODES[0],),
            "slow and diffusion and rocm and MI325 and cards_1",
        ),
        (
            "LTX legacy · LTX-2 two-stage T2V · 1-GPU",
            "mi300_1",
            120,
            "1",
            "1",
            "105m",
            "rocm-ltx2-two-stage-t2v-accuracy-weekly-1gpu",
            (_LTX_LEGACY_ACCURACY_NODES[1],),
            "slow and diffusion and rocm and MI325 and cards_1",
        ),
        (
            "LTX legacy · LTX-2.3 two-stage I2V · 1-GPU",
            "mi300_1",
            120,
            "1",
            "1",
            "105m",
            "rocm-ltx23-two-stage-i2v-accuracy-weekly-1gpu",
            (_LTX_LEGACY_ACCURACY_NODES[2],),
            "slow and diffusion and rocm and MI325 and cards_1",
        ),
        (
            "LTX-2.5 distilled accuracy · 1-GPU",
            "mi300_1",
            120,
            "1",
            "2",
            "105m",
            "rocm-ltx25-distilled-accuracy-weekly-1gpu",
            _LTX25_WEEKLY_DISTILLED_ACCURACY_NODES,
            "slow and diffusion and rocm and MI325 and cards_1",
        ),
        (
            "LTX-2.5 full one-stage accuracy · 1-GPU",
            "mi300_1",
            150,
            "1",
            "2",
            "135m",
            "rocm-ltx25-full-one-stage-accuracy-weekly-1gpu",
            _LTX25_WEEKLY_FULL_ONE_STAGE_ACCURACY_NODES,
            "slow and diffusion and rocm and MI325 and cards_1",
        ),
        (
            "LTX-2.5 full two-stage accuracy · 1-GPU",
            "mi300_1",
            180,
            "1",
            "2",
            "165m",
            "rocm-ltx25-full-two-stage-accuracy-weekly-1gpu",
            _LTX25_WEEKLY_FULL_TWO_STAGE_ACCURACY_NODES,
            "slow and diffusion and rocm and MI325 and cards_1",
        ),
        (
            "LTX-2.5 T2A accuracy · 1-GPU",
            "mi300_1",
            120,
            "1",
            "1",
            "105m",
            "rocm-ltx25-t2a-accuracy-weekly-1gpu",
            _LTX25_WEEKLY_T2A_ACCURACY_NODES,
            "slow and diffusion and rocm and MI325 and cards_1",
        ),
        (
            "LTX HSDP · 2-GPU",
            "mi300_2",
            180,
            "2",
            "1",
            "165m",
            "rocm-ltx-weekly-2gpu",
            ("tests/e2e/online_serving/test_ltx.py",),
            "slow and diffusion and rocm and MI325 and cards_2",
        ),
    )

    one_gpu_jobs = [job for job in jobs if job[3] == "1"]
    assert sum(int(job[4]) for job in one_gpu_jobs) == 19
    assert {path.split("::", maxsplit=1)[0] for job in one_gpu_jobs for path in job[7]} == set(_LTX_WEEKLY_1GPU_PATHS)

    for label, pool, timeout, gpus, tests, run_timeout, artifact, paths, marker in jobs:
        step = _find_step(label, AMD_WEEKLY_PIPELINE)
        assert step["grade"] == "Blocking"
        assert step["agent_pool"] == pool
        assert step["depends_on"] == "amd-build"
        assert step["mirror_hardwares"] == ["amdproduction"]
        assert step["timeout_in_minutes"] == timeout
        assert step["source_file_dependencies"] == ["diffusion_ltx_weekly", "rocm_diffusion_nightly_runner"]
        assert step["env"] == {
            "VLLM_ROCM_USE_AITER": "0",
            "DIFFUSION_ATTENTION_BACKEND": "TORCH_SDPA",
        }
        assert step["artifact_paths"] == [f"artifacts/{artifact}/**/*"]
        assert "retry" not in step
        assert len(step["commands"]) == 1

        tokens = [token for token in split(step["commands"][0]) if token.strip()]
        runner_index = tokens.index(runner)
        args = tokens[runner_index + 1 :]
        assert args[:4] == [gpus, tests, run_timeout, artifact]
        marker_index = args.index("-m")
        assert tuple(args[4:marker_index]) == paths
        assert args[marker_index + 1] == marker

        for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE, AMD_NIGHTLY_PIPELINE):
            assert label not in pipeline_path.read_text(encoding="utf-8")

    dependencies = yaml.safe_load(AMD_SOURCE_DEPENDENCIES.read_text(encoding="utf-8"))["source_file_dependencies"]
    ltx_dependencies = {
        dependency
        for item in dependencies["diffusion_ltx_weekly"]
        for dependency in (item if isinstance(item, list) else (item,))
    }
    for path in _LTX_WEEKLY_1GPU_PATHS:
        assert any(
            path == dependency or (dependency.endswith("/") and path.startswith(dependency))
            for dependency in ltx_dependencies
        )
    assert "vllm_omni/diffusion/models/ltx2/" in ltx_dependencies
    assert "tests/diffusion/models/ltx2/" in ltx_dependencies

    single_mark = 'hardware_marks(res={"cuda": "H100", "rocm": "MI325"})'
    two_card_mark = 'hardware_marks(res={"cuda": "H100", "rocm": "MI325"}, num_cards=2)'
    ltx_source = Path("tests/e2e/online_serving/test_ltx.py").read_text(encoding="utf-8")
    assert single_mark in ltx_source
    assert two_card_mark in ltx_source
    assert single_mark in Path("tests/e2e/online_serving/test_ltx25.py").read_text(encoding="utf-8")
    hardware_decorator = '@hardware_test(res={"cuda": ["H100", "B200"], "rocm": "MI325"}, num_cards=1)'
    for path in (
        "tests/e2e/online_serving/test_ltx25_audio.py",
        "tests/e2e/offline_inference/test_ltx25_audio.py",
    ):
        assert hardware_decorator in Path(path).read_text(encoding="utf-8")
    accuracy_decorator = '@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, num_cards=1)'
    assert accuracy_decorator in Path("tests/e2e/accuracy/ltx/test_ltx_official_similarity.py").read_text(
        encoding="utf-8"
    )
    assert (
        Path("tests/e2e/accuracy/ltx/test_ltx25_official_similarity.py")
        .read_text(encoding="utf-8")
        .count(accuracy_decorator)
        == 3
    )

    ready = _find_step("Diffusion · LTX DiffVAE Triton NA", AMD_READY_PIPELINE)
    assert ready["grade"] == "Blocking"
    assert ready["agent_pool"] == "mi300_1"
    assert ready["depends_on"] == "amd-build"
    assert ready["mirror_hardwares"] == ["amdproduction"]
    assert ready["source_file_dependencies"] == "diffusion_ltx_weekly"
    ready_command = "\n".join(ready["commands"])
    assert "tests/diffusion/models/ltx2/test_ltx2_diffvae_na3d.py" in ready_command
    assert "test_triton_na3d_matches_explicit_inward_shift_mask_on_rocm" in ready_command
    assert "core_model and rocm and MI325 and cards_1" in ready_command


_SANA_VIDEO_WEEKLY_NODES = (
    *(
        f"tests/e2e/online_serving/test_sana_video_expansion.py::test_sana_video_t2v_backends[{case}]"
        for case in (
            "native-480p",
            "diffusers-adapter-480p",
            "native-720p",
            "diffusers-adapter-720p",
        )
    ),
    *(
        f"tests/e2e/online_serving/test_sana_video_expansion.py::test_sana_video_i2v_variants[{case}]"
        for case in (
            "native-480p",
            "diffusers-adapter-480p",
            "native-720p",
            "diffusers-adapter-720p",
        )
    ),
    *(
        f"tests/e2e/accuracy/sana_video/test_sana_video_pipeline_alignment.py::"
        f"test_sana_video_quick_pipeline_stages_match_diffusers[None-{variant}]"
        for variant in ("480p", "720p")
    ),
    *(
        f"tests/e2e/accuracy/sana_video/test_sana_video_i2v_alignment.py::"
        f"test_sana_video_i2v_first_frame_latents_match_diffusers[None-{variant}]"
        for variant in ("480p", "720p")
    ),
)
_GLM_IMAGE_WEEKLY_NODES = (
    *(
        f"tests/e2e/online_serving/test_glm_image_expansion.py::test_glm_image[{case}-{mode}]"
        for case in ("baseline", "cachedit", "tensor_parallel_2", "hsdp_2", "sequence_parallel_2")
        for mode in ("t2i", "i2i")
    ),
    "tests/e2e/offline_inference/test_glm_image_autoround_w4a16_expansion.py::"
    "test_glm_image_autoround_w4a16_generates_image[omni_runner0]",
    "tests/e2e/offline_inference/test_glm_image_autoround_w4a16_expansion.py::"
    "test_glm_image_autoround_w4a16_image_to_image[omni_runner0]",
)
_PORTABLE_DIFFUSION_1GPU_NODES = (
    "tests/e2e/offline_inference/test_flux2_klein.py::test_flux2_klein_inpaint_deterministic[omni_runner0]",
    "tests/e2e/offline_inference/test_flux2_klein.py::"
    "test_flux2_klein_inpaint_different_seeds_different_output[omni_runner0]",
    "tests/e2e/offline_inference/test_stable_audio_expansion.py::test_stable_audio_quantization_and_teacache",
    "tests/e2e/offline_inference/test_stable_audio_expansion.py::test_stable_audio_cpu_offload",
    "tests/e2e/offline_inference/test_stable_audio_expansion.py::test_stable_audio_watermarking_opt_out",
    "tests/e2e/online_serving/test_stable_audio_online_expansion.py::"
    "test_stable_audio_t2a_online_with_watermarking[t2a]",
    "tests/e2e/offline_inference/test_z_image.py::test_zimage[omni_runner0-rocm]",
    "tests/e2e/offline_inference/test_z_image.py::test_zimage_denoise_graph[omni_runner0-rocm]",
    "tests/e2e/online_serving/test_flux_kontext_expansion.py::test_flux_kontext_text_to_image[base]",
    "tests/e2e/online_serving/test_flux_kontext_expansion.py::test_flux_kontext_image_edit[base]",
    "tests/e2e/online_serving/test_flux_kontext_expansion.py::test_flux_kontext_image_edit_no_negative[base]",
    "tests/e2e/online_serving/test_flux_kontext_expansion.py::test_flux_kontext_high_resolution[base]",
    "tests/e2e/online_serving/test_flux_kontext_expansion.py::test_flux_kontext_multiple_outputs[base]",
)
_PORTABLE_DIFFUSION_2GPU_NODES = (
    "tests/e2e/offline_inference/test_ernie_image_expansion.py::test_ernie_image_text_to_image[omni_runner0]",
    "tests/e2e/online_serving/test_ernie_image_expansion.py::test_ernie_image[tp_2_cpu_offload]",
    "tests/e2e/online_serving/test_nextstep_expansion.py::test_nextstep_11[nextstep_tp2_cpu_offload]",
    "tests/e2e/online_serving/test_nextstep_expansion.py::test_nextstep_11[nextstep_tp4_pipeline]",
)
_PORTABLE_DIFFUSION_4GPU_NODES = (
    "tests/e2e/online_serving/test_flux2_expansion.py::test_flux2_klein[cpu_offload]",
    "tests/e2e/online_serving/test_flux2_expansion.py::test_flux2_klein[omni_server1]",
    "tests/e2e/online_serving/test_flux2_expansion.py::test_flux2_klein[layerwise_ulysses2_ring2]",
    "tests/e2e/online_serving/test_flux2_expansion.py::test_flux2_klein[layerwise_tp2]",
    "tests/e2e/online_serving/test_flux2_expansion.py::test_flux2_klein[layerwise_hsdp]",
    "tests/e2e/online_serving/test_sd3_expansion.py::test_sd3_medium[omni_server0]",
    "tests/e2e/online_serving/test_sd3_expansion.py::test_sd3_medium[omni_server1]",
    "tests/e2e/online_serving/test_z_image.py::test_basic_001[default]",
    "tests/e2e/online_serving/test_z_image.py::test_different_sizes_001[default]",
    "tests/e2e/online_serving/test_zimage_expansion.py::test_zimage[parallel_cachedit_fp8_ring2_tp2]",
    "tests/e2e/online_serving/test_zimage_expansion.py::test_zimage[parallel_teacache_fp8_ulysses2_ring2]",
    "tests/e2e/online_serving/test_zimage_expansion.py::test_zimage[layerwise_ulysses2_ring2]",
    "tests/e2e/online_serving/test_zimage_expansion.py::test_zimage[layerwise_tp2]",
    "tests/e2e/online_serving/test_zimage_expansion.py::test_zimage[layerwise_hsdp]",
)
_FINAL_DIFFUSION_PARITY_WEEKLY_JOBS = (
    (
        "SANA-Video online and alignment · 1-GPU",
        "mi300_1",
        "1",
        "285m",
        300,
        "rocm-sana-video-weekly-1gpu",
        "slow and diffusion and rocm and MI300 and cards_1",
        "diffusion_sana_video_weekly",
        _SANA_VIDEO_WEEKLY_NODES,
    ),
    (
        "MammothModa2 functional and FP8 quality · 1-GPU",
        "mi300_1",
        "1",
        "285m",
        300,
        "rocm-mammoth-moda2-weekly-1gpu",
        "slow and diffusion and rocm and MI300 and cards_1",
        "diffusion_mammoth_moda2_weekly",
        (
            "tests/e2e/offline_inference/test_mammoth_moda2_expansion.py::test_mammothmoda2_t2i_e2e[omni_runner0]",
            "tests/diffusion/models/mammoth_moda2/test_mammoth_moda2_dit_quantization_quality.py::"
            "test_mammoth_moda2_dit_online_fp8_quality_and_memory",
        ),
    ),
    (
        "Helios streaming similarity · 1-GPU",
        "mi300_1",
        "1",
        "285m",
        300,
        "rocm-helios-weekly-1gpu",
        "slow and diffusion and rocm and MI300 and cards_1",
        "diffusion_helios_weekly",
        (
            "tests/e2e/accuracy/test_video_streaming_output_similarity.py::"
            "test_helios_streaming_output_matches_non_streaming[helios_distilled]",
        ),
    ),
    (
        "GLM-Image online and AutoRound · 2-GPU",
        "mi300_2",
        "2",
        "465m",
        480,
        "rocm-glm-image-weekly-2gpu",
        "slow and diffusion and rocm and MI300 and cards_2",
        "diffusion_glm_image_weekly",
        _GLM_IMAGE_WEEKLY_NODES,
    ),
    (
        "DreamZero OpenPI · 2-GPU",
        "mi300_2",
        "2",
        "285m",
        300,
        "rocm-dreamzero-weekly-2gpu",
        "slow and diffusion and rocm and MI300 and cards_2",
        "diffusion_dreamzero_weekly",
        ("tests/e2e/online_serving/test_dreamzero_expansion.py::test_dreamzero_openpi_online[omni_server0]",),
    ),
    (
        "HiDream-O1 accuracy · 2-GPU",
        "mi300_2",
        "2",
        "285m",
        300,
        "rocm-hidream-o1-weekly-2gpu",
        "slow and diffusion and rocm and MI300 and cards_2",
        "diffusion_hidream_o1_weekly",
        ("tests/e2e/accuracy/test_hidream_o1_image.py::test_hidream_o1_image_tp2_matches_baseline",),
    ),
    (
        "MAGI-2 serving smoke · 4-GPU",
        "mi300_4",
        "4",
        "285m",
        300,
        "rocm-magi2-weekly-4gpu",
        "slow and diffusion and rocm and MI300 and cards_4",
        "diffusion_magi2_weekly",
        ("tests/e2e/online_serving/test_magi2.py::test_magi2_preview_serving_smoke[resident_sp4_272p_one_step]",),
    ),
    (
        "Portable diffusion contracts · 1-GPU",
        "mi300_1",
        "1",
        "285m",
        300,
        "rocm-portable-diffusion-weekly-1gpu",
        "slow and diffusion and rocm and MI300 and cards_1",
        "diffusion_portable_1gpu_weekly",
        _PORTABLE_DIFFUSION_1GPU_NODES,
    ),
    (
        "Portable diffusion contracts · 2-GPU",
        "mi300_2",
        "2",
        "285m",
        300,
        "rocm-portable-diffusion-weekly-2gpu",
        "slow and diffusion and rocm and MI300 and cards_2",
        "diffusion_portable_2gpu_weekly",
        _PORTABLE_DIFFUSION_2GPU_NODES,
    ),
    (
        "Portable diffusion contracts · 4-GPU",
        "mi300_4",
        "4",
        "345m",
        360,
        "rocm-portable-diffusion-weekly-4gpu",
        "slow and diffusion and rocm and MI300 and cards_4",
        "diffusion_portable_4gpu_weekly",
        _PORTABLE_DIFFUSION_4GPU_NODES,
    ),
)
_FINAL_DIFFUSION_PARITY_WEEKLY_LABELS = {job[0] for job in _FINAL_DIFFUSION_PARITY_WEEKLY_JOBS}


def test_final_diffusion_parity_weekly_jobs_are_exact_blocking_owners() -> None:
    def flatten_paths(items: list) -> set[str]:
        paths: set[str] = set()
        for item in items:
            if isinstance(item, list):
                paths.update(flatten_paths(item))
            else:
                paths.add(item)
        return paths

    runner = ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh"
    group = _find_group("Diffusion E2E Weekly", AMD_WEEKLY_PIPELINE)
    matching = [step for step in group["steps"] if step["label"] in _FINAL_DIFFUSION_PARITY_WEEKLY_LABELS]
    assert len(matching) == len(_FINAL_DIFFUSION_PARITY_WEEKLY_JOBS)

    for (
        label,
        pool,
        gpus,
        run_timeout,
        step_timeout,
        artifact,
        marker,
        dependency,
        nodes,
    ) in _FINAL_DIFFUSION_PARITY_WEEKLY_JOBS:
        step = _find_step(label, AMD_WEEKLY_PIPELINE)
        assert step["grade"] == "Blocking"
        assert step["agent_pool"] == pool
        assert step["depends_on"] == "amd-build"
        assert step["mirror_hardwares"] == ["amdproduction"]
        assert step["timeout_in_minutes"] == step_timeout
        assert step["source_file_dependencies"] == [dependency, "rocm_diffusion_nightly_runner"]
        assert step["env"] == {
            "VLLM_ROCM_USE_AITER": "0",
            "DIFFUSION_ATTENTION_BACKEND": "TORCH_SDPA",
        }
        assert f"artifacts/{artifact}/**/*" in step["artifact_paths"]
        assert "retry" not in step
        assert len(step["commands"]) == 1
        tokens = split(step["commands"][0])
        runner_index = tokens.index(runner)
        args = tokens[runner_index + 1 :]
        assert args[:4] == [gpus, str(len(nodes)), run_timeout, artifact]
        marker_index = args.index("-m")
        assert tuple(args[4:marker_index]) == nodes
        assert args[marker_index + 1] == marker
        if label == "HiDream-O1 accuracy · 2-GPU":
            assert (
                'HIDREAM_O1_ACCURACY_ARTIFACT_DIR="$${BUILDKITE_BUILD_CHECKOUT_PATH:?}/artifacts/'
                'rocm-hidream-o1-weekly-2gpu/accuracy"' in step["commands"][0]
            )
        for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE, AMD_NIGHTLY_PIPELINE):
            assert label not in pipeline_path.read_text(encoding="utf-8")

    dependencies = _load_yaml(AMD_SOURCE_DEPENDENCIES)["source_file_dependencies"]
    dependency_contracts = {
        "diffusion_sana_video_weekly": {
            "vllm_omni/diffusion/models/sana_video/",
            "tests/e2e/online_serving/test_sana_video_expansion.py",
            "tests/e2e/accuracy/sana_video/test_sana_video_pipeline_alignment.py",
            "tests/e2e/accuracy/sana_video/test_sana_video_i2v_alignment.py",
        },
        "diffusion_mammoth_moda2_weekly": {
            "vllm_omni/diffusion/models/mammoth_moda2/",
            "vllm_omni/model_executor/models/mammoth_moda2/",
            "tests/e2e/offline_inference/test_mammoth_moda2_expansion.py",
        },
        "diffusion_helios_weekly": {
            "vllm_omni/diffusion/models/helios/",
            "tests/e2e/accuracy/test_video_streaming_output_similarity.py",
        },
        "diffusion_glm_image_weekly": {
            "vllm_omni/diffusion/models/glm_image/",
            "tests/e2e/online_serving/test_glm_image_expansion.py",
            "tests/e2e/offline_inference/test_glm_image_autoround_w4a16_expansion.py",
        },
        "diffusion_dreamzero_weekly": {
            "vllm_omni/diffusion/models/dreamzero/",
            "tests/e2e/online_serving/test_dreamzero_expansion.py",
        },
        "diffusion_hidream_o1_weekly": {
            "vllm_omni/diffusion/models/hidream_o1_image/",
            "tests/e2e/accuracy/test_hidream_o1_image.py",
        },
        "diffusion_magi2_weekly": {
            "vllm_omni/diffusion/models/magi2/",
            "tests/e2e/online_serving/test_magi2.py",
        },
        "diffusion_portable_1gpu_weekly": {
            "vllm_omni/diffusion/models/flux2/",
            "vllm_omni/diffusion/models/stable_audio/",
            "vllm_omni/diffusion/models/z_image/",
            "tests/e2e/online_serving/test_flux_kontext_expansion.py",
        },
        "diffusion_portable_2gpu_weekly": {
            "vllm_omni/diffusion/models/ernie_image/",
            "vllm_omni/diffusion/models/nextstep_1_1/",
            "tests/e2e/online_serving/test_nextstep_expansion.py",
        },
        "diffusion_portable_4gpu_weekly": {
            "vllm_omni/diffusion/models/flux2/",
            "vllm_omni/diffusion/models/sd3/",
            "vllm_omni/diffusion/models/z_image/",
            "tests/e2e/online_serving/test_zimage_expansion.py",
        },
    }
    for dependency, required in dependency_contracts.items():
        assert required <= flatten_paths(dependencies[dependency])

    mark_fragments = {
        "tests/e2e/online_serving/test_sana_video_expansion.py": (
            'hardware_marks(res={"cuda": "H100", "rocm": "MI300"})',
        ),
        "tests/e2e/online_serving/test_glm_image_expansion.py": (
            'hardware_marks(res={"cuda": "H100", "rocm": "MI300"}, num_cards=2)',
        ),
        "tests/e2e/online_serving/test_magi2.py": (
            'hardware_marks(res={"cuda": "H100", "rocm": "MI300"}, num_cards=4)',
        ),
        "tests/e2e/online_serving/test_flux_kontext_expansion.py": (
            'hardware_marks(res={"cuda": "L4", "rocm": "MI300"})',
        ),
        "tests/e2e/offline_inference/test_z_image.py": (
            '@hardware_test(res={"cuda": "L4", "rocm": "MI300", "xpu": "B60"}, '
            'num_cards={"cuda": 1, "rocm": 1, "xpu": 2})',
        ),
        "tests/e2e/online_serving/test_nextstep_expansion.py": ('res={"cuda": "L4", "rocm": "MI300", "xpu": "B60"}',),
        "tests/e2e/online_serving/test_flux2_expansion.py": (
            'hardware_marks(res={"cuda": "L4", "rocm": "MI300"}, num_cards=4)',
        ),
        "tests/e2e/online_serving/test_sd3_expansion.py": (
            'hardware_marks(res={"cuda": "L4", "rocm": "MI300"}, num_cards=4)',
        ),
        "tests/e2e/online_serving/test_zimage_expansion.py": (
            'hardware_marks(res={"cuda": "L4", "rocm": "MI300"}, num_cards=4)',
        ),
    }
    for source_path, fragments in mark_fragments.items():
        source = Path(source_path).read_text(encoding="utf-8")
        for fragment in fragments:
            assert fragment in source

    hidream_source = Path("tests/e2e/accuracy/test_hidream_o1_image.py").read_text(encoding="utf-8")
    assert 'H100_BASELINE_PATH = BASELINE_DIR / "hidream_o1_baseline.png"' in hidream_source
    assert 'MI300_BASELINE_PATH = BASELINE_DIR / "hidream_o1_mi300_baseline.png"' in hidream_source
    assert "current_omni_platform.is_rocm()" in hidream_source
    assert "SSIM_THRESHOLD = 0.8" in hidream_source
    assert "PSNR_THRESHOLD = 19.0" in hidream_source

    dreamzero_source = Path("tests/e2e/online_serving/test_dreamzero_expansion.py").read_text(encoding="utf-8")
    assert "DREAMZERO_INIT_TIMEOUT_S = 1800" in dreamzero_source
    assert "init_timeout=DREAMZERO_INIT_TIMEOUT_S" in dreamzero_source


def test_ltx_weekly_two_stage_accuracy_has_bounded_cold_start_headroom() -> None:
    accuracy_source = Path("tests/e2e/accuracy/ltx/test_ltx_official_similarity.py").read_text(encoding="utf-8")
    runner_source = Path("tests/e2e/accuracy/ltx/run_ltx_reference.py").read_text(encoding="utf-8")

    for case_name in (
        "ltx23_distilled_i2v",
        "ltx2_two_stage_layer_fused_t2v",
        "ltx23_two_stage_layer_fused_i2v",
    ):
        case_source = accuracy_source.split(f'name="{case_name}"', maxsplit=1)[1].split("    ),", maxsplit=1)[0]
        assert "omni_stage_init_timeout_s=1200" in case_source
        assert "omni_init_timeout_s=1800" in case_source
        assert "omni_process_timeout_s=2400" in case_source

    assert 'omni_args.extend(["--stage-init-timeout", str(case.omni_stage_init_timeout_s)])' in accuracy_source
    assert 'omni_args.extend(["--init-timeout", str(case.omni_init_timeout_s)])' in accuracy_source
    assert "_run(omni_args, env=env, timeout=case.omni_process_timeout_s)" in accuracy_source
    assert 'parser.add_argument("--stage-init-timeout", type=int)' in runner_source
    assert 'parser.add_argument("--init-timeout", type=int)' in runner_source
    assert 'omni_kwargs["stage_init_timeout"] = args.stage_init_timeout' in runner_source
    assert 'omni_kwargs["init_timeout"] = args.init_timeout' in runner_source


def test_ltx25_weekly_accuracy_has_bounded_cold_start_headroom() -> None:
    accuracy_source = Path("tests/e2e/accuracy/ltx/test_ltx25_official_similarity.py").read_text(encoding="utf-8")
    runner_source = Path("tests/e2e/accuracy/ltx/run_ltx25_reference.py").read_text(encoding="utf-8")

    assert "LTX25_OMNI_STAGE_INIT_TIMEOUT_S = 1200" in accuracy_source
    assert "LTX25_OMNI_INIT_TIMEOUT_S = 1800" in accuracy_source
    assert "LTX25_OMNI_PROCESS_TIMEOUT_S = 2400" in accuracy_source
    assert accuracy_source.count("+ _omni_runner_timeout_args()") == 3
    assert accuracy_source.count("timeout=LTX25_OMNI_PROCESS_TIMEOUT_S") == 3
    assert 'parser.add_argument("--stage-init-timeout", type=int)' in runner_source
    assert 'parser.add_argument("--init-timeout", type=int)' in runner_source
    assert runner_source.count('omni_kwargs["stage_init_timeout"] = args.stage_init_timeout') == 2
    assert runner_source.count('omni_kwargs["init_timeout"] = args.init_timeout') == 2


_SENSENOVA_U1_SMOKE_NODES = (
    "tests/e2e/offline_inference/test_sensenova_u1_expansion.py::test_sensenova_u1_lora_scale_and_deactivation",
    "tests/e2e/offline_inference/test_sensenova_u1_text2img_expansion.py::test_sensenova_u1_text2img",
    "tests/e2e/offline_inference/test_sensenova_u1_text2img_expansion.py::test_sensenova_u1_text2img_cache_dit",
    "tests/e2e/offline_inference/test_sensenova_u1_img2img_expansion.py::test_sensenova_u1_img2img",
    "tests/e2e/offline_inference/test_sensenova_u1_img2img_expansion.py::test_sensenova_u1_img2img_cache_dit",
)
_SENSENOVA_U1_ACCURACY_NODES = (
    "tests/e2e/offline_inference/test_sensenova_u1_text2img_expansion.py::test_sensenova_u1_text2img_pixel_accuracy",
    "tests/e2e/offline_inference/test_sensenova_u1_img2img_expansion.py::test_sensenova_u1_img2img_pixel_accuracy",
)


def test_sensenova_weekly_captures_both_platform_specific_accuracy_candidates() -> None:
    step = _find_step("SenseNova-U1 functional and accuracy · 1-GPU", AMD_WEEKLY_PIPELINE)
    assert step["grade"] == "Blocking"
    assert step["agent_pool"] == "mi300_1"
    assert step["depends_on"] == "amd-build"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["timeout_in_minutes"] == 600
    assert step["source_file_dependencies"] == ["diffusion_sensenova_u1_weekly", "rocm_diffusion_nightly_runner"]
    assert step["env"] == {
        "VLLM_ROCM_USE_AITER": "0",
        "DIFFUSION_ATTENTION_BACKEND": "TORCH_SDPA",
    }
    assert step["artifact_paths"] == ["artifacts/rocm-sensenova-u1-weekly-*/**/*"]
    assert "retry" not in step
    assert len(step["commands"]) == 1
    command = step["commands"][0]
    runner = ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh"
    assert command.count(runner) == 3
    assert "1 5 255m rocm-sensenova-u1-weekly-smoke" in command
    assert "1 1 150m rocm-sensenova-u1-weekly-t2i" in command
    assert "1 1 150m rocm-sensenova-u1-weekly-i2i" in command
    for node in (*_SENSENOVA_U1_SMOKE_NODES, *_SENSENOVA_U1_ACCURACY_NODES):
        assert node in command
    assert command.count("slow and diffusion and rocm and MI300 and cards_1") == 3
    assert "set +e" in command
    assert command.count("run_status=$$?") == 3
    assert 'exit "$$status"' in command
    assert 'SENSENOVA_U1_CI_IMAGE="amd-native:$${BUILDKITE_COMMIT:?}"' in command
    assert "rocm-sensenova-u1-weekly-t2i/accuracy" in command
    assert "rocm-sensenova-u1-weekly-i2i/accuracy" in command

    dependencies = _load_yaml(AMD_SOURCE_DEPENDENCIES)["source_file_dependencies"]["diffusion_sensenova_u1_weekly"]
    assert {
        "vllm_omni/diffusion/models/sensenova_u1/",
        "tests/e2e/accuracy/sensenova_u1.py",
        "tests/e2e/accuracy/sensenova_u1_reference.json",
        "tests/e2e/accuracy/sensenova_u1_reference_mi300.json",
    } <= set(dependencies)

    decorator = '@hardware_test(res={"cuda": "H100", "rocm": "MI300"})'
    assert decorator in Path("tests/e2e/offline_inference/test_sensenova_u1_expansion.py").read_text(encoding="utf-8")
    for source_path in (
        "tests/e2e/offline_inference/test_sensenova_u1_text2img_expansion.py",
        "tests/e2e/offline_inference/test_sensenova_u1_img2img_expansion.py",
    ):
        assert Path(source_path).read_text(encoding="utf-8").count(decorator) == 3
    helper = Path("tests/e2e/accuracy/sensenova_u1.py").read_text(encoding="utf-8")
    assert 'MI300_REFERENCE_PATH = Path(__file__).with_name("sensenova_u1_reference_mi300.json")' in helper
    assert 'return "MI300", name' in helper
    assert "normal accuracy runs do not create or refresh references" in helper


_COSMOS3_WEEKLY_NODES = (
    "tests/e2e/online_serving/test_cosmos3.py::test_text_to_image_001[default]",
    "tests/e2e/online_serving/test_cosmos3.py::test_video_generation_modes_001[default]",
    "tests/e2e/online_serving/test_cosmos3_transfer_auto.py::test_transfer_auto_uploaded_control_001[transfer_auto]",
)
_COSMOS3_T2I_NODE = "tests/e2e/online_serving/test_cosmos3.py::test_text_to_image_001"

_WAN21_VACE_WEEKLY_JOBS = (
    (
        "Wan2.1 VACE · 1-GPU",
        "mi300_1",
        "1",
        "2",
        "105m",
        120,
        "rocm-wan-vace-weekly-1gpu",
        (
            "tests/e2e/online_serving/test_wan_2_1_vace_expansion.py::test_wan_2_1_vace[single_card_cpu_offload]",
            "tests/e2e/online_serving/test_wan_2_1_vace_expansion.py::test_wan_2_1_vace[single_card_001]",
        ),
    ),
    (
        "Wan2.1 VACE · 2-GPU",
        "mi300_2",
        "2",
        "5",
        "165m",
        180,
        "rocm-wan-vace-weekly-2gpu",
        tuple(
            f"tests/e2e/online_serving/test_wan_2_1_vace_expansion.py::test_wan_2_1_vace[parallel_{index:03d}]"
            for index in range(1, 6)
        ),
    ),
)
_WAN21_VACE_WEEKLY_LABELS = {job[0] for job in _WAN21_VACE_WEEKLY_JOBS}


def test_cosmos3_weekly_is_blocking_and_replaces_narrow_nightly_owner() -> None:
    def flatten_paths(items: list) -> set[str]:
        paths: set[str] = set()
        for item in items:
            if isinstance(item, list):
                paths.update(flatten_paths(item))
            else:
                paths.add(item)
        return paths

    step = _find_step("Cosmos3 generation modes · 1-GPU", AMD_WEEKLY_PIPELINE)
    dependencies = _load_yaml(AMD_SOURCE_DEPENDENCIES)["source_file_dependencies"]

    assert step["grade"] == "Blocking"
    assert step["agent_pool"] == "mi300_1"
    assert step["depends_on"] == "amd-build"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["timeout_in_minutes"] == 390
    assert step["source_file_dependencies"] == [
        "diffusion_cosmos3_function",
        ".buildkite/amd/scripts/prewarm_aiter_mha.py",
        "rocm_diffusion_nightly_runner",
    ]
    assert step["env"] == {"VLLM_ROCM_USE_AITER": "1", "VLLM_IMAGE_FETCH_TIMEOUT": "60"}
    assert step["artifact_paths"] == ["artifacts/rocm-cosmos3-weekly/**/*"]
    assert "retry" not in step
    assert Path(".buildkite/amd/scripts/prewarm_aiter_mha.py").is_file()
    assert 'export AITER_JIT_DIR="/tmp/vllm-omni-cosmos3-aiter-$$BUILDKITE_JOB_ID"' in step["commands"]
    assert (
        'export TORCH_EXTENSIONS_DIR="/tmp/vllm-omni-cosmos3-torch-extensions-$$BUILDKITE_JOB_ID"' in step["commands"]
    )
    assert 'mkdir -p "$$AITER_JIT_DIR" "$$TORCH_EXTENSIONS_DIR"' in step["commands"]
    prewarm_command = next(item for item in step["commands"] if "prewarm_aiter_mha.py" in item)
    assert "timeout --signal=TERM --kill-after=2m 75m" in prewarm_command
    runner_command = next(item for item in step["commands"] if "run-rocm-diffusion-nightly.sh" in item)
    assert step["commands"].index(prewarm_command) < step["commands"].index(runner_command)

    tokens = split(runner_command)
    runner_index = tokens.index(".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh")
    assert tokens[runner_index + 1 :] == [
        "1",
        "3",
        "285m",
        "rocm-cosmos3-weekly",
        *_COSMOS3_WEEKLY_NODES,
        "-m",
        "slow and diffusion and rocm and MI300 and cards_1",
    ]

    dependency_paths = flatten_paths(dependencies["diffusion_cosmos3_function"])
    assert {
        "tests/e2e/online_serving/test_cosmos3.py",
        "tests/e2e/online_serving/test_cosmos3_transfer_auto.py",
        "vllm_omni/diffusion/models/cosmos3/",
        "vllm_omni/model_extras/cosmos3.py",
    } <= dependency_paths

    source = Path("tests/e2e/online_serving/test_cosmos3.py").read_text(encoding="utf-8")
    transfer_source = Path("tests/e2e/online_serving/test_cosmos3_transfer_auto.py").read_text(encoding="utf-8")
    assert 'SINGLE_CARD_MARKS = hardware_marks(res={"cuda": "H100", "rocm": "MI300"})' in source
    assert 'TRANSFER_AUTO_MARKS = hardware_marks(res={"cuda": "H100", "rocm": "MI300"})' in transfer_source

    nightly_source = AMD_NIGHTLY_PIPELINE.read_text(encoding="utf-8")
    assert "Cosmos3 T2I Function" not in nightly_source
    assert ":full_moon: Cosmos3 MI300 Nightly" not in nightly_source
    assert _steps_selecting_node(AMD_NIGHTLY_PIPELINE, _COSMOS3_T2I_NODE) == []


def test_wan21_vace_weekly_has_two_exact_blocking_rocm_jobs() -> None:
    def flatten_paths(items: list) -> set[str]:
        paths: set[str] = set()
        for item in items:
            if isinstance(item, list):
                paths.update(flatten_paths(item))
            else:
                paths.add(item)
        return paths

    group = _find_group("Diffusion E2E Weekly", AMD_WEEKLY_PIPELINE)
    probe_steps = [step for step in group["steps"] if step["label"] in _WAN21_VACE_WEEKLY_LABELS]
    assert len(probe_steps) == 2

    runner = ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh"
    for (
        label,
        agent_pool,
        expected_gpus,
        expected_tests,
        run_timeout,
        step_timeout,
        artifact_name,
        nodes,
    ) in _WAN21_VACE_WEEKLY_JOBS:
        step = _find_step(label, AMD_WEEKLY_PIPELINE)
        assert step["grade"] == "Blocking"
        assert step["agent_pool"] == agent_pool
        assert step["depends_on"] == "amd-build"
        assert step["mirror_hardwares"] == ["amdproduction"]
        assert step["timeout_in_minutes"] == step_timeout
        assert step["source_file_dependencies"] == "diffusion_wan2_1_vace_weekly"
        assert step["artifact_paths"] == [f"artifacts/{artifact_name}/**/*"]
        assert "retry" not in step

        assert len(step["commands"]) == 1
        command = step["commands"][0]
        assert "-m rocm" not in command
        tokens = split(command)
        runner_index = tokens.index(runner)
        assert tokens[runner_index + 1 :] == [
            expected_gpus,
            expected_tests,
            run_timeout,
            artifact_name,
            *nodes,
        ]

        for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE, AMD_NIGHTLY_PIPELINE):
            assert label not in pipeline_path.read_text(encoding="utf-8")

    dependencies = yaml.safe_load(AMD_SOURCE_DEPENDENCIES.read_text(encoding="utf-8"))["source_file_dependencies"]
    dependency_paths = flatten_paths(dependencies["diffusion_wan2_1_vace_weekly"])
    assert {
        "tests/e2e/online_serving/test_wan_2_1_vace_expansion.py",
        ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh",
        ".buildkite/amd/scripts/assert-pytest-collection.sh",
        "tests/conftest.py",
        "tests/helpers/mark.py",
        "tests/helpers/runtime.py",
        "tests/helpers/fixtures/",
        "vllm_omni/diffusion/models/wan2_2/",
        "vllm_omni/diffusion/cache/cachedit/",
        "vllm_omni/diffusion/distributed/",
        "vllm_omni/diffusion/offloader/",
        "vllm_omni/model_extras/vace.py",
        "vllm_omni/model_extras/registry.py",
    } <= dependency_paths

    source = Path("tests/e2e/online_serving/test_wan_2_1_vace_expansion.py").read_text(encoding="utf-8")
    assert 'SINGLE_CARD_FEATURE_MARKS = hardware_marks(res={"cuda": "H100", "rocm": "MI325"})' in source
    assert "PARALLEL_FEATURE_MARKS = hardware_marks(" in source
    assert 'res={"cuda": "H100", "rocm": "MI325"}, num_cards=2' in source


@pytest.mark.parametrize(
    "pipeline_path",
    [AMD_READY_PIPELINE, AMD_MERGE_PIPELINE, AMD_WEEKLY_PIPELINE],
    ids=["ready", "merge", "weekly"],
)
def test_v1_only_drama3_is_not_scheduled(pipeline_path: Path) -> None:
    """The retired V1-only workflow must not be advertised as an executable job."""
    assert not Path("tests/e2e/online_serving/test_drama_3.py").exists()
    pipeline = yaml.safe_load(pipeline_path.read_text(encoding="utf-8"))
    for step in _walk_steps(pipeline["steps"]):
        assert "Drama 3" not in step.get("label", "")
        assert "test_drama_3.py" not in "\n".join(step.get("commands", []))


_MOSS_WEEKLY_NODES = (
    "tests/e2e/offline_inference/test_moss_tts_expansion.py::test_moss_tts_delay_english[omni_runner0]",
    "tests/e2e/offline_inference/test_moss_tts_expansion.py::test_moss_tts_delay_chinese[omni_runner0]",
    "tests/e2e/offline_inference/test_moss_tts_expansion.py::test_moss_tts_delay_batch[omni_runner0]",
)


def test_moss_tts_weekly_selects_three_marked_nodes() -> None:
    step = _find_step("Moss TTS expansion · 1-GPU", AMD_WEEKLY_PIPELINE)
    command = "\n".join(step["commands"])
    dependencies = _load_yaml(AMD_SOURCE_DEPENDENCIES)["source_file_dependencies"]

    assert step["grade"] == "Blocking"
    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["timeout_in_minutes"] == 90
    assert step["source_file_dependencies"] == "tts_moss_tts_expansion"
    assert step["artifact_paths"] == ["artifacts/rocm-moss-tts-weekly/**/*"]
    assert "slow and tts and rocm and MI325 and cards_1" in command
    assert "--run-level full_model" in command
    assert "timeout --signal=TERM --kill-after=2m 75m" in command
    assert "Expected exactly three Moss TTS weekly ROCm nodes" in command
    assert "Expected exactly three executed Moss TTS weekly tests" in command
    assert "skipped != 0" in command
    assert 'collection_status="$${PIPESTATUS[0]}"' in command
    for node in _MOSS_WEEKLY_NODES:
        assert node in command
    assert "test_moss_tts_realtime" not in command
    moss_deps = dependencies["tts_moss_tts_expansion"]
    for dependency in (
        "tests/e2e/offline_inference/test_moss_tts_expansion.py",
        "tests/conftest.py",
        "tests/helpers/fixtures/runtime.py",
        "tests/helpers/runtime.py",
        "vllm_omni/engine/orchestrator.py",
        "vllm_omni/engine/stage_engine_core_proc.py",
        "vllm_omni/model_executor/models/moss_tts/",
        "vllm_omni/model_executor/stage_input_processors/moss_tts.py",
    ):
        assert dependency in moss_deps
    source = Path("tests/e2e/offline_inference/test_moss_tts_expansion.py").read_text(encoding="utf-8")
    assert "processing_moss_tts.MossTTSDelayProcessor" in source
    assert "processor_cls.from_pretrained" in source
    assert "AutoProcessor.from_pretrained" not in source
    for pipeline_path in (
        AMD_READY_PIPELINE,
        AMD_MERGE_PIPELINE,
        AMD_NIGHTLY_PIPELINE,
    ):
        pipeline_text = pipeline_path.read_text(encoding="utf-8")
        assert "Moss TTS expansion · 1-GPU" not in pipeline_text


def test_weekly_tts_jobs_match_cuda_files_on_rocm() -> None:
    def flatten_paths(items: list) -> set[str]:
        paths: set[str] = set()
        for item in items:
            if isinstance(item, list):
                paths.update(flatten_paths(item))
            else:
                paths.add(item)
        return paths

    jobs = {
        "CosyVoice3 offline and online · 1-GPU": {
            "timeout": 180,
            "test_timeout": 150,
            "count": 5,
            "artifact_name": "rocm-cosyvoice3-weekly",
            "dependency": "tts_cosyvoice3_function",
            "files": (
                "tests/e2e/offline_inference/test_cosyvoice3_expansion.py",
                "tests/e2e/online_serving/test_cosyvoice3_tts_expansion.py",
            ),
        },
        "Qwen3-TTS word timestamps · 1-GPU": {
            "timeout": 120,
            "test_timeout": 90,
            "count": 3,
            "artifact_name": "rocm-qwen3-tts-word-timestamps-weekly",
            "dependency": "tts_qwen3_tts_function",
            "files": ("tests/e2e/online_serving/test_qwen3_tts_word_timestamps.py",),
        },
        "VoxCPM2 TTS · 1-GPU": {
            "timeout": 180,
            "test_timeout": 150,
            "count": 9,
            "artifact_name": "rocm-voxcpm2-tts-weekly",
            "dependency": "tts_voxcpm2_weekly",
            "env": {},
            "files": (
                "tests/e2e/offline_inference/test_voxcpm2_tts.py",
                "tests/e2e/online_serving/test_voxcpm2_tts.py",
                "tests/e2e/online_serving/test_voxcpm2_tts_expansion.py",
                "tests/e2e/online_serving/test_voxcpm2_tts_lora.py",
            ),
        },
        "Voxtral TTS · 1-GPU": {
            "timeout": 210,
            "test_timeout": 180,
            "count": 10,
            "artifact_name": "rocm-voxtral-tts-weekly",
            "dependency": "tts_voxtral_weekly",
            "env": {},
            "files": (
                "tests/e2e/offline_inference/test_voxtral_tts_expansion.py",
                "tests/e2e/online_serving/test_voxtral_tts_expansion.py",
            ),
        },
        "Moss TTS realtime and online · 1-GPU": {
            "timeout": 180,
            "test_timeout": 150,
            "count": 6,
            "artifact_name": "rocm-moss-tts-extended-weekly",
            "dependency": "tts_moss_tts_extended_weekly",
            "files": (
                "tests/e2e/offline_inference/test_moss_tts_realtime.py",
                "tests/e2e/offline_inference/test_moss_tts_realtime_expansion.py",
                "tests/e2e/online_serving/test_moss_tts_expansion.py",
            ),
        },
        "Moss TTS Nano · 1-GPU": {
            "timeout": 210,
            "test_timeout": 180,
            "count": 9,
            "artifact_name": "rocm-moss-tts-nano-weekly",
            "dependency": "tts_moss_tts_nano_weekly",
            "files": (
                "tests/e2e/offline_inference/test_moss_tts_nano_expansion.py",
                "tests/e2e/online_serving/test_moss_tts_nano_expansion.py",
            ),
        },
        "Higgs Audio V2 · 1-GPU": {
            "timeout": 210,
            "test_timeout": 180,
            "count": 9,
            "artifact_name": "rocm-higgs-audio-v2-weekly",
            "dependency": "tts_higgs_audio_v2_weekly",
            "files": (
                "tests/e2e/offline_inference/test_higgs_audio_v2_expansion.py",
                "tests/e2e/online_serving/test_higgs_audio_v2_expansion.py",
            ),
        },
        "Higgs Audio V3 · 1-GPU": {
            "timeout": 240,
            "test_timeout": 210,
            "count": 15,
            "artifact_name": "rocm-higgs-audio-v3-weekly",
            "dependency": "tts_higgs_audio_v3_weekly",
            "files": ("tests/e2e/online_serving/test_higgs_audio_v3.py",),
        },
        "OmniVoice offline and graph parity · 1-GPU": {
            "timeout": 240,
            "test_timeout": 210,
            "count": 4,
            "artifact_name": "rocm-omnivoice-offline-parity-weekly",
            "dependency": "tts_omnivoice_offline_parity_weekly",
            "files": (
                "tests/e2e/offline_inference/test_omnivoice_expansion.py",
                "tests/e2e/online_serving/test_omnivoice_parity.py",
            ),
        },
        "OmniVoice online · 1-GPU": {
            "timeout": 300,
            "test_timeout": 270,
            "count": 19,
            "artifact_name": "rocm-omnivoice-online-weekly",
            "dependency": "tts_omnivoice_online_weekly",
            "files": ("tests/e2e/online_serving/test_omnivoice_expansion.py",),
        },
        "Step-Audio-2 offline and online · 1-GPU": {
            "timeout": 300,
            "test_timeout": 270,
            "count": 5,
            "artifact_name": "rocm-step-audio2-weekly",
            "dependency": "tts_step_audio2_weekly",
            "files": (
                "tests/e2e/offline_inference/test_step_audio2_expansion.py",
                "tests/e2e/online_serving/test_step_audio2_expansion.py",
            ),
        },
        "Ming TTS · 1-GPU": {
            "timeout": 240,
            "test_timeout": 210,
            "count": 6,
            "artifact_name": "rocm-ming-tts-weekly",
            "dependency": "tts_ming_weekly",
            "files": (
                "tests/e2e/offline_inference/test_ming_tts_expansion.py",
                "tests/e2e/online_serving/test_ming_tts_expansion.py",
            ),
        },
        "GLM TTS · 1-GPU": {
            "timeout": 240,
            "test_timeout": 210,
            "count": 5,
            "artifact_name": "rocm-glm-tts-weekly",
            "dependency": "tts_glm_weekly",
            "env": {
                "VLLM_OMNI_FAILED_SPEECH_AUDIO_DIR": "artifacts/rocm-glm-tts-weekly",
            },
            "files": (
                "tests/e2e/offline_inference/test_glm_tts_expansion.py",
                "tests/e2e/online_serving/test_glm_tts_expansion.py",
            ),
        },
        "IndexTTS2 · 1-GPU": {
            "timeout": 240,
            "test_timeout": 210,
            "count": 3,
            "artifact_name": "rocm-indextts2-weekly",
            "dependency": "tts_indextts2_weekly",
            "files": (
                "tests/e2e/offline_inference/test_indextts2_expansion.py",
                "tests/e2e/online_serving/test_indextts2_expansion.py",
            ),
        },
        "Breeze TTS 2 · 1-GPU": {
            "timeout": 210,
            "test_timeout": 180,
            "count": 5,
            "artifact_name": "rocm-breeze-tts2-weekly",
            "dependency": "tts_breeze_tts2_weekly",
            "files": ("tests/e2e/online_serving/test_breeze_tts_2.py",),
        },
        "Gepard-1.0 · 1-GPU": {
            "timeout": 360,
            "test_timeout": 300,
            "count": 16,
            "artifact_name": "rocm-gepard-weekly",
            "dependency": "tts_gepard_weekly",
            "level_marker": "all",
            "run_level": "full_model",
            "setup_fragments": (
                "nemo_toolkit[tts]==2.7.3",
                "--overrides /tmp/gepard-overrides.txt",
            ),
            "files": (
                "tests/e2e/offline_inference/test_gepard_tts.py",
                "tests/e2e/online_serving/test_gepard_tts.py",
            ),
        },
        "MOSS-TTS v1.5 · 1-GPU": {
            "timeout": 240,
            "test_timeout": 210,
            "count": 1,
            "artifact_name": "rocm-moss-tts-v15-weekly",
            "dependency": "tts_moss_v15_weekly",
            "files": ("tests/e2e/offline_inference/test_moss_tts_v1_5_expansion.py",),
        },
        "Audex offline S2S · 1-GPU": {
            "timeout": 120,
            "test_timeout": 90,
            "count": 1,
            "artifact_name": "rocm-audex-s2s-weekly",
            "dependency": "tts_audex_s2s_weekly",
            "env": {"AUDEX_E2E_30B": "0"},
            "run_level": "full_model",
            "files": ("tests/e2e/offline_inference/test_audex_s2s.py",),
        },
        "MiniMax Music3 · 1-GPU": {
            "timeout": 360,
            "test_timeout": 330,
            "count": 2,
            "artifact_name": "rocm-minimax-music3-weekly",
            "dependency": "tts_minimax_music3_weekly",
            "files": ("tests/e2e/online_serving/test_minimax_music3.py",),
        },
    }
    expected_env = {
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    dependencies = _load_yaml(AMD_SOURCE_DEPENDENCIES)["source_file_dependencies"]
    group = _find_group("TTS E2E Weekly", AMD_WEEKLY_PIPELINE)
    labels = [step["label"] for step in group["steps"]]

    assert "Audex TTS/TTA/S2S · 1-GPU" not in labels
    assert "YuE2 online · 1-GPU" not in labels
    parity = _find_step("Speech and Omni Parity · 1-GPU", AMD_WEEKLY_PIPELINE)
    for path in (
        "tests/e2e/online_serving/test_audex_tta.py",
        "tests/e2e/online_serving/test_audex_tts.py",
        "tests/e2e/online_serving/test_yue2.py",
    ):
        assert _steps_selecting_node(AMD_WEEKLY_PIPELINE, path) == [parity]
    audex = _find_step("Audex offline S2S · 1-GPU", AMD_WEEKLY_PIPELINE)
    assert _steps_selecting_node(AMD_WEEKLY_PIPELINE, "tests/e2e/offline_inference/test_audex_s2s.py") == [audex]
    for path in (
        "tests/e2e/offline_inference/test_audex_tts.py",
        "tests/e2e/offline_inference/test_audex_s2t.py",
        "tests/e2e/offline_inference/test_audex_tta.py",
    ):
        assert _steps_selecting_node(AMD_WEEKLY_PIPELINE, path) == []
    assert set(jobs) < set(labels)
    for label, expected in jobs.items():
        step = _find_step(label, AMD_WEEKLY_PIPELINE)
        command = "\n".join(step["commands"])
        artifact_name = cast(str, expected["artifact_name"])
        dependency = cast(str, expected["dependency"])
        files = cast(tuple[str, ...], expected["files"])
        level_marker = cast(str, expected.get("level_marker", "slow"))
        run_level = cast(str, expected.get("run_level", "full_model"))
        setup_fragments = cast(tuple[str, ...], expected.get("setup_fragments", ()))

        assert step["agent_pool"] == "mi300_1"
        assert step["depends_on"] == "amd-build"
        assert step["mirror_hardwares"] == ["amdproduction"]
        assert step["grade"] == "Blocking"
        assert step["timeout_in_minutes"] == expected["timeout"]
        assert step["source_file_dependencies"] == dependency
        assert step["env"] == expected_env | cast(dict[str, str], expected.get("env", {}))
        assert step["artifact_paths"] == [f"artifacts/{artifact_name}/**/*"]
        assert "retry" not in step
        assert "VLLM_ALLOW_LONG_MAX_MODEL_LEN" in command
        assert "VLLM_USE_DEEP_GEMM" in command
        assert "VLLM_MOE_USE_DEEP_GEMM" in command
        assert ".buildkite/amd/scripts/run-rocm-full-model-nightly.sh" in command
        assert f"ROCM_E2E_LEVEL_MARKER={level_marker}" in command
        if "run_level" in expected:
            assert f"ROCM_E2E_RUN_LEVEL={run_level}" in command
        assert f"ROCM_E2E_TIMEOUT_MINUTES={expected['test_timeout']}" in command
        assert f"{files[0]} {expected['count']} tts {artifact_name}" in command
        for path in files:
            assert path in command
        for fragment in setup_fragments:
            assert fragment in command

        dependency_paths = flatten_paths(dependencies[dependency])
        assert ".buildkite/amd/scripts/run-rocm-full-model-nightly.sh" in dependency_paths
        assert set(files) <= dependency_paths
        assert "vllm_omni/entrypoints/omni_base.py" in dependency_paths
        assert "vllm_omni/metrics/utils.py" in dependency_paths
        assert "vllm_omni/outputs/" in dependency_paths
        if dependency == "tts_breeze_tts2_weekly":
            assert "vllm_omni/worker/" in dependency_paths

        for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE, AMD_NIGHTLY_PIPELINE):
            assert label not in pipeline_path.read_text(encoding="utf-8")

    marker_counts = {
        "tests/e2e/offline_inference/test_cosyvoice3_expansion.py": 1,
        "tests/e2e/online_serving/test_cosyvoice3_tts_expansion.py": 3,
        "tests/e2e/online_serving/test_qwen3_tts_word_timestamps.py": 3,
        "tests/e2e/offline_inference/test_voxcpm2_tts.py": 3,
        "tests/e2e/online_serving/test_voxcpm2_tts.py": 2,
        "tests/e2e/online_serving/test_voxcpm2_tts_expansion.py": 2,
        "tests/e2e/online_serving/test_voxcpm2_tts_lora.py": 2,
        "tests/e2e/offline_inference/test_voxtral_tts_expansion.py": 2,
        "tests/e2e/online_serving/test_voxtral_tts_expansion.py": 8,
        "tests/e2e/offline_inference/test_moss_tts_realtime.py": 2,
        "tests/e2e/offline_inference/test_moss_tts_realtime_expansion.py": 1,
        "tests/e2e/online_serving/test_moss_tts_expansion.py": 3,
        "tests/e2e/offline_inference/test_moss_tts_nano_expansion.py": 4,
        "tests/e2e/online_serving/test_moss_tts_nano_expansion.py": 5,
        "tests/e2e/offline_inference/test_higgs_audio_v2_expansion.py": 3,
        "tests/e2e/online_serving/test_higgs_audio_v2_expansion.py": 6,
        "tests/e2e/online_serving/test_higgs_audio_v3.py": 15,
        "tests/e2e/offline_inference/test_omnivoice_expansion.py": 2,
        "tests/e2e/online_serving/test_omnivoice_expansion.py": 18,
        "tests/e2e/online_serving/test_omnivoice_parity.py": 2,
        "tests/e2e/offline_inference/test_step_audio2_expansion.py": 2,
        "tests/e2e/online_serving/test_step_audio2_expansion.py": 2,
        "tests/e2e/offline_inference/test_ming_tts_expansion.py": 4,
        "tests/e2e/online_serving/test_ming_tts_expansion.py": 2,
        "tests/e2e/offline_inference/test_glm_tts_expansion.py": 1,
        "tests/e2e/online_serving/test_glm_tts_expansion.py": 3,
        "tests/e2e/offline_inference/test_indextts2_expansion.py": 1,
        "tests/e2e/online_serving/test_indextts2_expansion.py": 2,
        "tests/e2e/online_serving/test_breeze_tts_2.py": 4,
        "tests/e2e/offline_inference/test_gepard_tts.py": 3,
        "tests/e2e/online_serving/test_gepard_tts.py": 11,
        "tests/e2e/offline_inference/test_moss_tts_v1_5_expansion.py": 1,
        "tests/e2e/offline_inference/test_audex_s2s.py": 1,
        "tests/e2e/online_serving/test_minimax_music3.py": 2,
    }
    for path, expected_count in marker_counts.items():
        assert Path(path).read_text(encoding="utf-8").count('"rocm": "MI325"') == expected_count

    breeze_source = Path("tests/e2e/online_serving/test_breeze_tts_2.py").read_text(encoding="utf-8")
    assert '"input": "今天天气很好，非常适合去公园散步。"' in breeze_source
    assert '"input": "你好，欢迎使用语音合成系统。今天的天气很好。"' not in breeze_source
    assert '"transcript_escalation_model": "large-v3"' in breeze_source
    assert '"transcript_model":' not in breeze_source

    indextts_source = Path("tests/e2e/online_serving/test_indextts2_expansion.py").read_text(encoding="utf-8")
    stable_indextts_prompt = '"input": "Please read this sentence clearly and naturally."'
    assert indextts_source.count(stable_indextts_prompt) == 1
    assert indextts_source.count('"input": "Hello, this is a voice cloning demo."') == 1
    assert indextts_source.count('"transcript_language": "en"') == 1
    assert indextts_source.count('"transcript_escalation_model": "large-v3"') == 1
    assert "SAMPLE_RATE = 22050" in indextts_source
    assert '"expected_sample_rate": SAMPLE_RATE' in indextts_source

    glm_offline_source = Path("tests/e2e/offline_inference/test_glm_tts_expansion.py").read_text(encoding="utf-8")
    assert 'TRANSCRIPT_LANGUAGE = "zh"' in glm_offline_source
    assert 'TRANSCRIPT_ESCALATION_MODEL = "large-v3"' in glm_offline_source
    assert "language=TRANSCRIPT_LANGUAGE" in glm_offline_source
    assert glm_offline_source.count('"transcript_language": TRANSCRIPT_LANGUAGE') == 1
    assert glm_offline_source.count('"transcript_escalation_model": TRANSCRIPT_ESCALATION_MODEL') == 1

    glm_online_source = Path("tests/e2e/online_serving/test_glm_tts_expansion.py").read_text(encoding="utf-8")
    assert 'TRANSCRIPT_LANGUAGE = "zh"' in glm_online_source
    assert 'TRANSCRIPT_ESCALATION_MODEL = "large-v3"' in glm_online_source
    assert glm_online_source.count('"transcript_language": TRANSCRIPT_LANGUAGE') == 2
    assert glm_online_source.count('"transcript_escalation_model": TRANSCRIPT_ESCALATION_MODEL') == 2

    cosy_source = Path("tests/e2e/offline_inference/test_cosyvoice3_expansion.py").read_text(encoding="utf-8")
    assert 'id="sync"' in cosy_source
    assert 'id="async_chunk"' in cosy_source
    nightly_text = AMD_NIGHTLY_PIPELINE.read_text(encoding="utf-8")
    assert "CosyVoice3 Offline Zero-shot Smoke" not in nightly_text
    assert "rocm-cosyvoice3-offline-nightly" not in nightly_text

    runner = Path(".buildkite/amd/scripts/run-rocm-full-model-nightly.sh")
    assert os.access(runner, os.X_OK)
    runner_text = runner.read_text(encoding="utf-8")
    assert "ROCM_E2E_RUN_LEVEL" in runner_text
    assert '"$level_marker" == advanced_model' in runner_text
    assert '"$level_marker" == all' in runner_text
    assert '-m "$marker_expression"' in runner_text
    assert '--run-level "$run_level"' in runner_text


def test_stable_audio_cpu_offload_has_one_blocking_nightly_owner() -> None:
    label = "Stable Audio CPU Offload"
    step = _find_step(label, AMD_NIGHTLY_PIPELINE)
    assert step["grade"] == "Blocking"
    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["timeout_in_minutes"] == 60
    assert step["artifact_paths"] == ["artifacts/rocm-stable-audio-cpu-offload/**/*"]
    assert "retry" not in step
    assert step["env"] == {"STABLE_AUDIO_ROCM_CPU_OFFLOAD_CHECK": "1"}
    _assert_build_scoped_aiter_mha_cache(
        step,
        "tests/diffusion/offloader/test_diffusion_cpu_offload.py",
        publishes=False,
    )

    assert split(step["commands"][-1]) == [
        "bash",
        ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh",
        "1",
        "1",
        "45m",
        "rocm-stable-audio-cpu-offload",
        "tests/diffusion/offloader/test_diffusion_cpu_offload.py"
        "::test_cpu_offload_diffusion_model[stabilityai/stable-audio-open-1.0]",
        "-m",
        "full_model and rocm and MI325 and cards_1",
    ]

    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        text = pipeline_path.read_text(encoding="utf-8")
        assert label not in text
        assert "STABLE_AUDIO_ROCM_CPU_OFFLOAD_CHECK" not in text
        assert "full_model and rocm and MI325 and cards_1" not in text


def test_stable_audio_layerwise_offload_is_one_blocking_nightly_job() -> None:
    step = _find_step("Stable Audio Layerwise Offload", AMD_NIGHTLY_PIPELINE)
    command = "\n".join(step["commands"])
    nightly = _load_yaml(AMD_NIGHTLY_PIPELINE)
    nightly_labels = [item.get("label") for item in _walk_steps(nightly["steps"])]

    assert nightly_labels.count("Stable Audio Layerwise Offload") == 1
    assert step["grade"] == "Blocking"
    assert step["agent_pool"] == "mi300_1"
    assert step["depends_on"] == "amd-build"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["timeout_in_minutes"] == 60
    assert step["source_file_dependencies"] == [
        "diffusion_offloader",
        "diffusion_stable_audio_function",
    ]
    assert step["artifact_paths"] == ["artifacts/rocm-stable-audio-layerwise-offload/**/*"]
    assert "retry" not in step
    assert "full_model and diffusion and rocm and MI325 and cards_1" in command
    assert "--run-level full_model" in command
    assert "timeout --signal=TERM --kill-after=2m 45m" in command
    assert STABLE_AUDIO_LAYERWISE_NODE in command
    assert "test_diffusion_cpu_offload.py" not in command
    assert "riverclouds/qwen_image_random" not in command
    assert "if pytest --collect-only -q" in command
    assert "else\n  exit $$?" in command
    assert "PIPESTATUS[0]" in command
    assert "Expected exactly one Stable Audio layerwise-offload node" in command
    assert "Expected exactly one executed Stable Audio layerwise-offload test" in command
    assert "skipped != 0" in command
    _assert_build_scoped_aiter_mha_cache(
        step,
        "tests/diffusion/offloader/test_diffusion_layerwise_offload.py",
        publishes=False,
    )
    cpu_offload = "\n".join(_find_step("Stable Audio CPU Offload", AMD_NIGHTLY_PIPELINE)["commands"])
    assert "test_diffusion_layerwise_offload.py" not in cpu_offload
    for pipeline_path in (AMD_READY_PIPELINE, AMD_WEEKLY_PIPELINE):
        text = pipeline_path.read_text(encoding="utf-8")
        assert 'label: "Stable Audio Layerwise Offload"' not in text


def test_amd_runner_preserves_piped_failures_and_empty_collection() -> None:
    runner = AMD_RUNNER.read_text(encoding="utf-8")
    template = AMD_TEMPLATE.read_text(encoding="utf-8")

    assert "set -euo pipefail" in runner
    assert "if /bin/bash -o pipefail -c" in runner
    assert 'exit "${test_status}"' in runner
    assert 'exit "${exit_code}"' in runner
    assert 'VLLM_CI_ALLOW_NO_TESTS:-0}" == "1"' in runner
    assert template.count('{% if step.grade and step.grade == "Blocking" %}') == 2
    assert template.count("soft_fail: true") == 2


def test_qwen_image_diffusers_accuracy_is_one_blocking_nightly_job() -> None:
    step = _find_step("Qwen-Image Diffusers Accuracy", AMD_NIGHTLY_PIPELINE)
    assert step["grade"] == "Blocking"
    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["timeout_in_minutes"] == 180
    commands = "\n".join(step["commands"])
    assert "slow and diffusion and rocm and MI325 and cards_1" in commands
    assert "--run-level full_model" in commands
    assert "--collect-only" in commands
    nodes = (
        "tests/e2e/accuracy/test_qwen_image.py::test_qwen_image_matches_diffusers",
        "tests/e2e/accuracy/test_qwen_image.py::test_qwen_image_matches_diffusers_pixelwise",
    )
    pytest_command = commands[commands.index("pytest -s -v") :]
    offsets = [pytest_command.index(node) for node in nodes]
    assert offsets == sorted(offsets)
    assert all(commands.count(f'"{node}"') == 2 for node in nodes)
    assert "Expected exactly two Qwen-Image accuracy nodes" in commands
    assert "exit 5" in commands
    assert "pytest.xml" in commands
    assert step["env"]["DIFFUSION_ATTENTION_BACKEND"] == "TORCH_SDPA"
    assert "tests/e2e/accuracy/test_qwen_image.py" in commands
    assert "test_diffusers_backend_similarity.py" not in commands
    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        text = pipeline_path.read_text(encoding="utf-8")
        assert "Qwen-Image Diffusers Accuracy" not in text


WAN22_SIMILARITY = "tests/e2e/accuracy/wan22_i2v/test_wan22_i2v_video_similarity.py"
WAN22_2GPU_NODES = (
    f"{WAN22_SIMILARITY}::test_wan22_i2v_diffusers_offline_generates_video",
    f"{WAN22_SIMILARITY}::test_wan22_i2v_online_serving_generates_video",
    f"{WAN22_SIMILARITY}::test_wan22_i2v_serving_matches_diffusers_video_similarity",
)


def test_wan22_ti2v_collects_the_single_gpu_cuda_workload_on_rocm() -> None:
    step = _find_step("Diffusion X2V · Perf · Wan2.2 TI2V-5B · 1-GPU", AMD_NIGHTLY_PIPELINE)
    assert (step["agent_pool"], step["grade"]) == ("mi300_1", "NonBlocking")
    _assert_build_scoped_aiter_mha_cache(step, "run-rocm-diffusion-nightly.sh", publishes=False)
    args = split(step["commands"][-1])
    assert args[2:4] == ["1", "1"]
    assert args[args.index("-m") + 1] == "full_model and diffusion and rocm and MI325 and cards_1"
    config = Path(args[args.index("--test-config-file") + 1])
    (case,) = [
        c for c in json.loads(config.read_text(encoding="utf-8")) if c["test_name"] == "test_wan22_ti2v_single_device"
    ]
    hardware = case["mark"][0]["hardware_marks"]
    assert hardware["res"]["cuda"] == "H100"
    assert hardware["res"]["rocm"] == "MI325" and hardware["num_cards"] == 1
    (params,) = [p for p in case["benchmark_params"] if p.get("enabled", True)]
    body = params["extra_body"]
    assert (body["width"], body["height"], body["num_frames"], body["num_inference_steps"]) == (1280, 704, 121, 50)


def test_wan22_accuracy_has_one_blocking_comparison_job() -> None:
    two = _find_step("Wan2.2 I2V Accuracy 2 GPU", AMD_NIGHTLY_PIPELINE)
    group = _find_group(":full_moon: Wan2.2 Accuracy MI300 Nightly", AMD_NIGHTLY_PIPELINE)
    assert [step["label"] for step in group["steps"]] == ["Wan2.2 I2V Accuracy 2 GPU"]
    assert two["agent_pool"] == "mi300_2"
    two_commands = "\n".join(two["commands"])
    assert two["grade"] == "Blocking"
    assert two["timeout_in_minutes"] == 180
    assert two["env"]["DIFFUSION_ATTENTION_BACKEND"] == "TORCH_SDPA"
    two_marker = "full_model and diffusion and rocm and MI325 and (cards_1 or cards_2)"
    assert two_marker in two_commands
    assert 'and cards_2"' not in two_commands
    pytest_command = two_commands[two_commands.index("pytest -s -v") :]
    offsets = [pytest_command.index(node) for node in WAN22_2GPU_NODES]
    assert offsets == sorted(offsets)
    assert two_commands.count(WAN22_2GPU_NODES[0]) == 2
    assert "tests/e2e/accuracy/wan22_i2v/result" in two_commands
    assert "test_diffusers_backend_similarity.py" not in two_commands
    assert "--collect-only" in two_commands
    assert "Expected exactly three Wan2.2 accuracy nodes" in two_commands
    assert "exit 5" in two_commands
    similarity = Path(WAN22_SIMILARITY).read_text(encoding="utf-8")
    assert "require_similarity_artifacts" in similarity
    assert "write_accuracy_result" in similarity
    assert "Missing offline artifacts" not in similarity
    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        text = pipeline_path.read_text(encoding="utf-8")
        assert "Wan2.2 I2V Accuracy" not in text


def test_wan22_similarity_fails_when_offline_baseline_is_removed(tmp_path: Path) -> None:
    from tests.e2e.accuracy.wan22_i2v.prerequisite import require_similarity_artifacts

    online = tmp_path / "online.mp4"
    online.write_bytes(b"online")
    with pytest.raises(AssertionError, match="offline.mp4"):
        require_similarity_artifacts(
            [
                online,
                tmp_path / "offline.mp4",
                tmp_path / "offline_metadata.json",
            ]
        )


def test_wan22_similarity_accepts_complete_artifacts(tmp_path: Path) -> None:
    from tests.e2e.accuracy.wan22_i2v.prerequisite import require_similarity_artifacts

    paths = []
    for name in ("online.mp4", "offline.mp4", "offline_metadata.json"):
        path = tmp_path / name
        path.write_bytes(b"x")
        paths.append(path)
    require_similarity_artifacts(paths)


def test_hunyuan_image3_lora_accuracy_is_one_blocking_nightly_job() -> None:
    step = _find_step("HunyuanImage3 LoRA Accuracy", AMD_NIGHTLY_PIPELINE)
    assert step["grade"] == "Blocking"
    assert step["agent_pool"] == "mi300_4"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["timeout_in_minutes"] == 180
    commands = "\n".join(step["commands"])
    assert "full_model and diffusion and rocm and MI325 and cards_4" in commands
    assert "--run-level full_model" in commands
    assert "--collect-only" in commands
    assert "exit 5" in commands
    assert "pytest.xml" in commands
    assert "test_hunyuan_image3_lora.py::test_hunyuan_image3_dit_lora_generation" in commands
    assert "Expected exactly one HunyuanImage3 LoRA accuracy node" in commands
    assert step["env"]["DIFFUSION_ATTENTION_BACKEND"] == "TORCH_SDPA"
    assert step["env"]["HUNYUAN_IMAGE3_DEVICES"] == "0,1,2,3"
    assert "test_hunyuan_image3_lora.py" in commands
    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        text = pipeline_path.read_text(encoding="utf-8")
        assert "HunyuanImage3 LoRA Accuracy" not in text


def test_hunyuanvideo15_accuracy_is_one_blocking_nightly_job() -> None:
    step = _find_step("HunyuanVideo-1.5 Video Similarity", AMD_NIGHTLY_PIPELINE)
    assert step["grade"] == "Blocking"
    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["timeout_in_minutes"] == 180
    commands = "\n".join(step["commands"])
    assert "slow and diffusion and rocm and MI325 and cards_1" in commands
    assert "--run-level full_model" in commands
    assert "--collect-only" in commands
    assert "exit 5" in commands
    assert "pytest.xml" in commands
    assert step["env"]["DIFFUSION_ATTENTION_BACKEND"] == "TORCH_SDPA"
    assert "hunyuanvideo15_t2v" in commands
    assert "hunyuanvideo15_i2v" in commands
    assert "test_hunyuanvideo15_t2v.py" not in commands
    expected_nodes = (
        "test_hunyuanvideo15_t2v_diffusers_offline_generates_video",
        "test_hunyuanvideo15_t2v_online_serving_generates_video",
        "test_hunyuanvideo15_t2v_serving_matches_offline_video_similarity",
        "test_hunyuanvideo15_i2v_diffusers_offline_generates_video",
        "test_hunyuanvideo15_i2v_online_serving_generates_video",
        "test_hunyuanvideo15_i2v_serving_matches_offline_video_similarity",
    )
    for node in expected_nodes:
        assert node in commands
    assert "Expected exactly $${#nodes[@]} HunyuanVideo-1.5 accuracy nodes" in commands
    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        text = pipeline_path.read_text(encoding="utf-8")
        assert "HunyuanVideo-1.5 Video Similarity" not in text


def test_minimax_h3_accuracy_jobs_are_blocking() -> None:
    timeline = _find_step("MiniMax-H3 Timeline Guide Accuracy", AMD_NIGHTLY_PIPELINE)
    i2va = _find_step("MiniMax-H3 I2VA Ref2VA Accuracy", AMD_NIGHTLY_PIPELINE)
    assert timeline["agent_pool"] == "mi300_2"
    assert i2va["agent_pool"] == "mi300_4"
    pairs = (
        (
            timeline,
            "full_model and diffusion and rocm and MI325 and cards_2",
            "tests/e2e/accuracy/minimax_h3/test_minimax_h3_timeline_guides.py",
        ),
        (
            i2va,
            "full_model and diffusion and rocm and MI325 and cards_4",
            "tests/e2e/accuracy/minimax_h3/test_minimax_h3_i2va_ref2va_similarity.py",
        ),
    )
    for step, marker, path in pairs:
        assert step["grade"] == "Blocking"
        assert step["timeout_in_minutes"] == 180
        assert step["env"]["DIFFUSION_ATTENTION_BACKEND"] == "TORCH_SDPA"
        commands = "\n".join(step["commands"])
        assert marker in commands
        assert path in commands
    timeline_commands = "\n".join(timeline["commands"])
    assert "test_minimax_h3_timeline_guides_condition_frames_and_audio" in timeline_commands
    assert "Expected exactly one MiniMax-H3 timeline accuracy node" in timeline_commands
    i2va_commands = "\n".join(i2va["commands"])
    assert "test_minimax_h3_i2va_matches_official_reference" in i2va_commands
    assert "test_minimax_h3_ref2va_matches_official_reference" in i2va_commands
    assert "--collect-only" in timeline_commands
    assert "exit 5" in timeline_commands
    assert "run-rocm-diffusion-nightly.sh" in i2va_commands
    assert "4 2 165m rocm-minimax-h3-i2va" in i2va_commands
    assert 'exit "$$status"' in i2va_commands
    assert "cp -a tests/e2e/accuracy/artifacts/." in i2va_commands
    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        text = pipeline_path.read_text(encoding="utf-8")
        assert "MiniMax-H3 Timeline Guide Accuracy" not in text
        assert "MiniMax-H3 I2VA Ref2VA Accuracy" not in text


def test_qwen3_tts_base_single_card_c1_collects_one_latency_result() -> None:
    step = _find_step("Qwen3-TTS Base C1 Latency · 1-GPU", AMD_NIGHTLY_PIPELINE)
    assert (step["agent_pool"], step["grade"]) == ("mi300_1", "NonBlocking")
    assert step["artifact_paths"] == ["artifacts/rocm-qwen3-tts-base-c1/**/*"]
    (command,) = step["commands"]
    args = split(command)
    assert args[args.index("--gpus") + 1] == "1"
    assert args[args.index("--baseline") + 1] == "collect"
    model = "test_qwen3_tts_base_single_card_c1"
    config = json.loads(Path("tests/dfx/perf/tests/test_tts.json").read_text(encoding="utf-8"))
    (case,) = [entry for entry in config if entry["test_name"] == model]
    hardware = case["mark"][0]["hardware_marks"]
    assert (hardware["res"]["rocm"], hardware["num_cards"]) == ("MI325", 1)
    assert case["server_params"]["stage_overrides"] == {"0": {"devices": "0"}, "1": {"devices": "0"}}
    (phase,) = [p for p in case["benchmark_params"] if p.get("enabled", True)]
    assert phase["max_concurrency"] == [1]
    suffix = "_".join(phase[k] for k in ("task", "eval_phase", "dataset_name"))
    assert args[args.index("--expect-results") :] == ["--expect-results", model, "1", "--cases", f"{model}-{suffix}"]


def test_qwen3_tts_nightly_splits_c1_latency_from_throughput_and_stress() -> None:
    latency = _find_step("Qwen3-TTS C1 Latency Qualification", AMD_NIGHTLY_PIPELINE)
    remaining = _find_step("Qwen3-TTS Perf", AMD_NIGHTLY_PIPELINE)
    for step in (latency, remaining):
        assert step["retry"]["automatic"] == [{"exit_status": 42, "limit": 2}]
    assert latency["grade"] == "NonBlocking"
    assert remaining["grade"] == "NonBlocking"
    expected_nodes = (
        (
            "test_qwen3_tts_base-voice_clone_latency_seed-tts",
            "test_qwen3_tts_customvoice-default_voice_latency_seed-tts-text",
            "test_qwen3_tts_voicedesign-voice_design_latency_seed-tts-design",
        ),
        (
            "test_qwen3_tts_base-voice_clone_throughput_seed-tts",
            "test_qwen3_tts_customvoice-default_voice_throughput_seed-tts-text",
            "test_qwen3_tts_customvoice-default_voice_stress_seed-tts-text",
            "test_qwen3_tts_voicedesign-voice_design_throughput_seed-tts-design",
            "test_qwen3_tts_voicedesign-voice_design_stress_seed-tts-design",
        ),
    )
    expected_results = (
        {
            "test_qwen3_tts_base": "1",
            "test_qwen3_tts_customvoice": "1",
            "test_qwen3_tts_voicedesign": "1",
        },
        {
            "test_qwen3_tts_base": "3",
            "test_qwen3_tts_customvoice": "4",
            "test_qwen3_tts_voicedesign": "4",
        },
    )
    for step, cases, results, kind in zip(
        (latency, remaining), expected_nodes, expected_results, ("latency", "perf"), strict=True
    ):
        artifact = f"rocm-qwen3-tts-{kind}"
        assert step["agent_pool"] == "mi300_2"
        assert step["depends_on"] == "amd-build"
        assert step["mirror_hardwares"] == ["amdproduction"]
        assert step["timeout_in_minutes"] == 180
        assert step["source_file_dependencies"] == [
            "tts_qwen3_tts_perf",
            "rocm_tts_perf_runner",
            "ci_rocm",
            "omni_gpu_workers",
        ]
        assert step["env"] == {
            "MIOPEN_FIND_MODE": "FAST",
            "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
        }
        assert step["artifact_paths"] == [f"artifacts/{artifact}/**/*"]
        (command,) = step["commands"]
        args = split(command)
        assert args[:6] == [
            "python3",
            ".buildkite/amd/scripts/run_rocm_tts_perf.py",
            "--gpus",
            "2",
            "--artifact-name",
            artifact,
        ]
        index = args.index("--cases")
        assert args[6:index] == [
            token for model, count in results.items() for token in ("--expect-results", model, count)
        ]
        assert tuple(args[index + 1 :]) == cases
    config = json.loads(Path("tests/dfx/perf/tests/test_tts.json").read_text(encoding="utf-8"))
    selected = {
        "test_qwen3_tts_base",
        "test_qwen3_tts_customvoice",
        "test_qwen3_tts_voicedesign",
    }
    seen: set[str] = set()
    for case in config:
        name = case["test_name"]
        res = case["mark"][0]["hardware_marks"]["res"]
        if name in selected:
            seen.add(name)
            assert res["rocm"] == "MI325"
            assert case["mark"][0]["hardware_marks"]["num_cards"] == 2
        for phase in case["benchmark_params"]:
            if phase.get("eval_phase") == "quality":
                assert phase.get("enabled") is False
            baseline = phase.get("baseline")
            if isinstance(baseline, dict):
                assert "MI325" not in baseline
    assert seen == selected
    latency_models = {case.split("-", 1)[0] for case in expected_nodes[0]}
    latencies = [
        phase
        for case in config
        if case["test_name"] in latency_models
        for phase in case["benchmark_params"]
        if phase["eval_phase"] == "latency"
    ]
    assert len(latencies) == len(expected_nodes[0])
    for phase in latencies:
        assert phase["max_concurrency"] == [1]
        assert phase["baseline"]["MI300"]
    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        text = pipeline_path.read_text(encoding="utf-8")
        assert "Qwen3-TTS Perf" not in text
        assert "Qwen3-TTS C1 Latency Qualification" not in text


def test_minicpmo_accuracy_nightly_jobs_block_on_one_gpu() -> None:
    group = _find_group(":full_moon: MiniCPM-o 4.5 Accuracy MI300 Nightly", AMD_NIGHTLY_PIPELINE)
    jobs = (
        ("MiniCPM-o 4.5 Daily-Omni Accuracy", "test_minicpmo_4_5_daily_omni_accuracy_bench", "daily-omni"),
        ("MiniCPM-o 4.5 Seed-TTS Accuracy", "test_minicpmo_4_5_seed_tts_wer_bench", "seed-tts"),
    )

    assert [step["label"] for step in group["steps"]] == [label for label, _, _ in jobs]
    for step, (label, node, kind) in zip(group["steps"], jobs, strict=True):
        artifact = f"rocm-minicpmo-{kind}-accuracy"
        assert step["grade"] == "Blocking"
        assert step["agent_pool"] == "mi300_1"
        assert step["mirror_hardwares"] == ["amdproduction"]
        assert step["timeout_in_minutes"] == 180
        assert step["source_file_dependencies"] == ["omni_minicpmo_4_5_accuracy", "ci_rocm", "omni_gpu_workers"]
        assert step["artifact_paths"] == [f"artifacts/{artifact}/**/*"]
        assert step["env"]["ROCM_E2E_TIMEOUT_MINUTES"] == "165"
        commands = "\n".join(step["commands"])
        if kind == "daily-omni":
            runner_command = step["commands"][2]
            assert step["env"]["ACC_BENCH_RESULT_DIR"] == (
                f"$${{BUILDKITE_BUILD_CHECKOUT_PATH:?}}/artifacts/{artifact}/results"
            )
            assert 'rm -f "$${ACC_BENCH_RESULT_DIR:?}"/result_acc_*_daily_omni_*.json' in commands
        else:
            runner_command = commands.split("; then", 1)[0].removeprefix("if ")
            # test_prewarm_hf_weights.py owns the weight prewarm list.
            assert {k: v for k, v in step["env"].items() if k != "VLLM_CI_PREWARM_HF_MODELS"} == {
                "ROCM_E2E_TIMEOUT_MINUTES": "165",
                "SEED_TTS_WER_EVAL": "1",
                "SEED_TTS_SIM_EVAL": "1",
                "VLLM_OMNI_CODE2WAV_WATCHDOG_TIMEOUT_S": "60",
            }
            assert "cp -a tests/e2e/accuracy/minicpmo_4_5/results/." in commands
            assert 'exit "$$status"' in commands
        assert split(runner_command.replace("\\\n", " ")) == [
            "bash",
            ".buildkite/amd/scripts/run-rocm-full-model-nightly.sh",
            f"tests/e2e/accuracy/minicpmo_4_5/test_minicpmo_4_5.py::{node}",
            "1",
            "omni",
            artifact,
        ]
        assert "SEED_TTS_EVAL_DEVICE" not in commands
        assert "SEED_TTS_UTMOS_EVAL" not in commands
        for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
            assert label not in pipeline_path.read_text(encoding="utf-8")


def test_minicpmo_perf_collection_matches_enabled_rocm_cases() -> None:
    step = _find_step("Omni · Perf · MiniCPM-o 4.5 Seed-TTS and Daily-Omni · 2-GPU", AMD_NIGHTLY_PIPELINE)
    args = split(step["commands"][-1])
    assert args[args.index("-m") + 1] == "full_model and omni and rocm and MI325 and cards_2"
    config = Path(args[args.index("--test-config-file") + 1])
    cases: list[str] = []
    for entry in json.loads(config.read_text(encoding="utf-8")):
        marks = entry["mark"]
        hardware = next(m["hardware_marks"] for m in marks if isinstance(m, dict) and "hardware_marks" in m)
        if hardware["res"].get("rocm") != "MI325" or hardware["num_cards"] != 2:
            continue
        assert "full_model" in marks and "omni" in marks
        cases.extend(p.get("name") or p["dataset_name"] for p in entry["benchmark_params"] if p.get("enabled", True))

    assert sorted(cases) == ["daily-omni", "turn-seed-tts-c1", "turn-seed-tts-c16-c32", "turn-seed-tts-c64"]
    assert args[2:4] == ["2", str(len(cases))]


def test_minicpmo_daily_omni_uses_deterministic_half_sample() -> None:
    path = Path("tests/e2e/accuracy/minicpmo_4_5/test_minicpmo_4_5.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assignments = {
        target.id: statement.value
        for statement in tree.body
        if isinstance(statement, ast.Assign)
        for target in statement.targets
        if isinstance(target, ast.Name)
    }
    num_prompts = ast.literal_eval(assignments["_DAILY_OMNI_NUM_PROMPTS"])
    accuracy_floor = ast.literal_eval(assignments["_MIN_DAILY_OMNI_ACCURACY"])
    assert num_prompts == 599
    assert accuracy_floor == 0.75
    assert 455 / num_prompts >= accuracy_floor
    assert 450 / num_prompts >= accuracy_floor
    assert 449 / num_prompts < accuracy_floor

    test_function = next(
        statement
        for statement in tree.body
        if isinstance(statement, ast.FunctionDef) and statement.name == "test_minicpmo_4_5_daily_omni_accuracy_bench"
    )
    build_call = next(
        node
        for node in ast.walk(test_function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "build_acc_benchmark_cli_argv"
    )
    num_prompts = next(keyword.value for keyword in build_call.keywords if keyword.arg == "num_prompts")
    assert isinstance(num_prompts, ast.Name)
    assert num_prompts.id == "_DAILY_OMNI_NUM_PROMPTS"
    assert any(
        isinstance(node, ast.Constant) and node.value == "--daily-omni-save-eval-items"
        for node in ast.walk(test_function)
    )


@pytest.mark.parametrize(
    ("overrides", "should_pass"),
    [
        ({}, True),
        (None, False),
        ({"daily_omni_evaluated_ok": 598}, False),
        ({"daily_omni_no_gold": 1}, False),
        ({"daily_omni_request_failed": 1}, False),
    ],
    ids=["half-sample", "skipped", "partial", "missing-gold", "failed-request"],
)
def test_minicpmo_daily_omni_requires_half_dataset(
    tmp_path: Path, overrides: dict[str, int] | None, should_pass: bool
) -> None:
    step = _find_step("MiniCPM-o 4.5 Daily-Omni Accuracy", AMD_NIGHTLY_PIPELINE)
    check = step["commands"][-1].split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    if overrides is not None:
        metrics = {"daily_omni_evaluated_ok": 599, "daily_omni_no_gold": 0, "daily_omni_request_failed": 0}
        metrics.update(overrides)
        (tmp_path / "result_acc_MiniCPM-o-4_5_daily_omni_test.json").write_text(json.dumps(metrics), encoding="utf-8")
    result = subprocess.run([sys.executable, "-c", check, str(tmp_path)], capture_output=True, text=True)
    assert (result.returncode == 0) == should_pass, result.stderr


@pytest.mark.parametrize(("case", "grade"), [("T2I", "Blocking"), ("IT2I", "NonBlocking")])
def test_qwen_image_21_accuracy_nightly_splits_the_qualified_case(case: str, grade: str) -> None:
    step = _find_step(f"Qwen-Image 2.1 {case} Accuracy", AMD_NIGHTLY_PIPELINE)
    assert step["grade"] == grade
    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["timeout_in_minutes"] == 180
    assert step["source_file_dependencies"] == ["diffusion_qwen_image_21_accuracy", "ci_rocm"]
    commands = "\n".join(step["commands"])
    assert "full_model and diffusion and rocm and MI325 and cards_1" in commands
    assert step["env"]["QWEN_IMAGE_21_CALIBRATE"] == "0"
    assert step["env"]["DIFFUSION_ATTENTION_BACKEND"] == "TORCH_SDPA"
    assert "setup_reference.sh" in commands
    assert f"test_qwen_image_21_matches_reference[{case.lower()}]" in commands
    other_case = "it2i" if case == "T2I" else "t2i"
    assert f"test_qwen_image_21_matches_reference[{other_case}]" not in commands
    assert 'exit "$$status"' in commands
    assert "cp -a tests/e2e/accuracy/artifacts/." in commands
    accuracy_test = Path("tests/e2e/accuracy/qwen_image_21/test_qwen_image_21.py").read_text(encoding="utf-8")
    assert "write_accuracy_result" in accuracy_test
    assert "write_json_artifact" not in accuracy_test
    if case == "T2I":
        assert "run-rocm-diffusion-nightly.sh" in commands
        assert "1 1 165m rocm-qwen-image-21-t2i" in commands
        assert "status=$$?" in commands
        assert step["artifact_paths"] == ["artifacts/rocm-qwen-image-21-t2i/**/*"]
        assert step["env"]["ACC_BENCH_RESULT_DIR"] == (
            "$${BUILDKITE_BUILD_CHECKOUT_PATH:?}/artifacts/rocm-qwen-image-21-t2i/accuracy-results"
        )
        dependencies = yaml.safe_load(AMD_SOURCE_DEPENDENCIES.read_text(encoding="utf-8"))["source_file_dependencies"]
        for script in ("run-rocm-diffusion-nightly.sh", "assert-pytest-collection.sh"):
            assert f".buildkite/amd/scripts/{script}" in dependencies["diffusion_qwen_image_21_accuracy"]
        policy = json.loads(Path("tests/e2e/accuracy/qwen_image_21/thresholds.json").read_text(encoding="utf-8"))
        assert policy["status"] == "selected"
        assert policy["t2i"]["default"] == {"ssim": 0.99, "psnr": 40.0}
        assert not policy.get("expected_xfail", {}).get("t2i")
    else:
        assert "--run-level full_model" in commands
        assert "--collect-only" in commands
        assert "exit 5" in commands
        assert "pytest.xml" in commands
        assert "Expected exactly $${#nodes[@]} Qwen-Image 2.1 accuracy nodes" in commands
    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        assert f"Qwen-Image 2.1 {case} Accuracy" not in pipeline_path.read_text(encoding="utf-8")


def test_omni_duplex_eval_c1_is_separate_from_the_completion_guard() -> None:
    perf = _find_step("MiniCPM-o Omni-DuplexEval C1 Perf", AMD_NIGHTLY_PIPELINE)
    guard = _find_step("MiniCPM-o Omni-DuplexEval CI Guard", AMD_NIGHTLY_PIPELINE)
    assert (perf["agent_pool"], perf["grade"]) == ("mi300_2", "NonBlocking")
    assert perf["artifact_paths"] == ["artifacts/rocm-omni-duplex-eval-c1/**/*"]
    assert perf["env"]["BENCHMARK_DIR"] != guard["env"]["BENCHMARK_DIR"]
    args = split(perf["commands"][-1])
    guard_args = split(guard["commands"][-1])
    assert args[2:4] == ["2", "1"]
    assert args[args.index("-k") + 1] == "c1_perf"
    assert guard_args[guard_args.index("-k") + 1] == "not c1_perf"
    for key in ("-m", "--test-config-file"):
        assert args[args.index(key) + 1] == guard_args[guard_args.index(key) + 1]
    (entry,) = json.loads(Path(args[args.index("--test-config-file") + 1]).read_text(encoding="utf-8"))
    (c1,) = [p for p in entry["benchmark_params"] if p.get("enabled", True) and p.get("name") == "c1_perf"]
    assert (c1["max_concurrency"], c1["num_prompts"], c1["duplex_eval_evaluate"]) == ([1], [15], False)


def test_omni_duplex_eval_is_one_blocking_nightly_completion_job() -> None:
    step = _find_step("MiniCPM-o Omni-DuplexEval CI Guard", AMD_NIGHTLY_PIPELINE)
    assert step["grade"] == "Blocking"
    assert "rocm_diffusion_nightly_runner" in step["source_file_dependencies"]
    assert step["agent_pool"] == "mi300_2"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["timeout_in_minutes"] == 240
    commands = "\n".join(step["commands"])
    assert "full_model and omni and rocm and MI325 and cards_2" in commands
    assert "run-rocm-diffusion-nightly.sh 2 1 220m rocm-omni-duplex-eval" in commands
    assert step["artifact_paths"] == ["artifacts/rocm-omni-duplex-eval/**/*"]
    root = "$${BUILDKITE_BUILD_CHECKOUT_PATH:?}/artifacts/rocm-omni-duplex-eval"
    assert step["env"]["BENCHMARK_DIR"] == f"{root}/benchmark-results"
    assert step["env"]["ACC_BENCH_RESULT_DIR"] == f"{root}/accuracy"
    assert "test_minicpmo_4_5_omni_duplex_eval.json" in commands
    assert '-k "not c1_perf"' in commands
    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        text = pipeline_path.read_text(encoding="utf-8")
        assert "MiniCPM-o Omni-DuplexEval CI Guard" not in text


def test_qwen_image_backend_similarity_is_one_blocking_nightly_job() -> None:
    step = _find_step("Qwen-Image Diffusers Backend Similarity", AMD_NIGHTLY_PIPELINE)
    assert step["grade"] == "Blocking"
    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["timeout_in_minutes"] == 180
    assert step["source_file_dependencies"] == ["diffusion_qwen_image_accuracy", "ci_rocm"]
    assert step["env"]["DIFFUSION_ATTENTION_BACKEND"] == "TORCH_SDPA"
    assert step["artifact_paths"] == ["artifacts/rocm-qwen-image-backend-similarity/**/*"]
    commands = "\n".join(step["commands"])
    assert "slow and diffusion and rocm and MI325 and cards_1" in commands
    assert '-k "2i_matches_diffusers"' in commands
    assert "test_diffusers_backend_t2i_matches_diffusers" in commands
    assert "Expected exactly one Qwen-Image backend similarity node" in commands
    assert "--collect-only" in commands
    assert "exit 5" in commands
    assert "pytest.xml" in commands
    assert "Expected exactly one executed Qwen-Image backend similarity test" in commands
    accuracy_test = Path("tests/e2e/accuracy/test_diffusers_backend_similarity.py").read_text(encoding="utf-8")
    assert "torch.version.hip is not None" in accuracy_test
    assert "@pytest.mark.slow" in accuracy_test
    assert "pytestmark = [pytest.mark.full_model, pytest.mark.diffusion]" not in accuracy_test
    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        text = pipeline_path.read_text(encoding="utf-8")
        assert "Qwen-Image Diffusers Backend Similarity" not in text


_NIGHTLY_PROMOTED_ACCURACY_DOC_JOBS = (
    ("Qwen3-Omni Documentation Examples", 7, "Qwen3-Omni documentation", "ROCM_QWEN3_DOC_ARTIFACT_DIR"),
    ("Wan2.2 I2V Accuracy 2 GPU", 3, "Wan2.2 I2V accuracy", "ROCM_WAN22_ACCURACY_2GPU_ARTIFACT_DIR"),
    ("HunyuanImage3 LoRA Accuracy", 1, "HunyuanImage3 LoRA accuracy", "ROCM_HUNYUANIMAGE3_LORA_ARTIFACT_DIR"),
    (
        "HunyuanVideo-1.5 Video Similarity",
        6,
        "HunyuanVideo-1.5 video similarity",
        "ROCM_HUNYUANVIDEO15_ACCURACY_ARTIFACT_DIR",
    ),
    ("MiniMax-H3 Timeline Guide Accuracy", 1, "MiniMax-H3 timeline accuracy", "ROCM_MINIMAX_H3_TIMELINE_ARTIFACT_DIR"),
)


@pytest.mark.parametrize(
    "scenario",
    ["pass", "wrong-count", "zero-collection", "skipped", "failure", "error", "pytest-failure", "timeout"],
)
def test_qwen3_accuracy_collection_execution_guard(tmp_path: Path, scenario: str) -> None:
    step = _find_step("Qwen3-Omni Accuracy", AMD_NIGHTLY_PIPELINE)
    commands = "\n".join(step["commands"])
    selector = (
        "tests/e2e/accuracy/qwen3_omni/test_qwen3_omni.py "
        '-m "full_model and rocm and MI325 and cards_2" --run-level "full_model"'
    )

    assert step["grade"] == "Blocking"
    assert commands.count(selector) == 2
    assert "--collect-only" in commands
    assert "grep -c '::' || true" in commands

    collected_tests = 0 if scenario == "zero-collection" else 2
    tests = 2 + int(scenario == "wrong-count")
    _assert_nightly_junit_guard(
        tmp_path,
        step_label="Qwen3-Omni Accuracy",
        command_fragment="RUN_QWEN3_ACCURACY",
        expected_message="Expected every collected Qwen3-Omni accuracy test to run and pass",
        artifact_env="ROCM_QWEN3_ACCURACY_ARTIFACT_DIR",
        job_id_prefix="qwen3-accuracy-guard",
        pytest_status=int(scenario == "pytest-failure"),
        tests=tests,
        collected_tests=collected_tests,
        skipped=int(scenario == "skipped"),
        failures=int(scenario == "failure"),
        errors=int(scenario == "error"),
        timeout_status=124 if scenario == "timeout" else None,
        expected_status={"pass": 0, "pytest-failure": 1, "timeout": 124}.get(scenario, 5),
        extra_env={"BUILDKITE_BUILD_CHECKOUT_PATH": str(tmp_path)},
    )


@pytest.mark.parametrize("label,count,name,artifact_env", _NIGHTLY_PROMOTED_ACCURACY_DOC_JOBS)
@pytest.mark.parametrize(
    "scenario", ["pass", "skipped", "wrong-count", "zero-tests", "failure", "error", "pytest-failure", "timeout"]
)
def test_promoted_nightly_accuracy_doc_execution_guard(
    tmp_path: Path, label: str, count: int, name: str, artifact_env: str, scenario: str
) -> None:
    assert _find_step(label, AMD_NIGHTLY_PIPELINE)["grade"] == "Blocking"
    pytest_status = 1 if scenario == "pytest-failure" else 0
    timeout_status = 124 if scenario == "timeout" else None
    tests = 0 if scenario == "zero-tests" else count + int(scenario == "wrong-count")
    expected_status = {"pass": 0, "pytest-failure": 1, "timeout": 124}.get(scenario, 5)
    _assert_nightly_junit_guard(
        tmp_path,
        step_label=label,
        command_fragment="pytest -s -v",
        expected_message=f"Expected exactly {count} executed {name} tests",
        artifact_env=artifact_env,
        job_id_prefix="nightly-promotion-guard",
        pytest_status=pytest_status,
        tests=tests,
        skipped=int(scenario == "skipped"),
        failures=int(scenario == "failure"),
        errors=int(scenario == "error"),
        timeout_status=timeout_status,
        expected_status=expected_status,
        extra_env={"BUILDKITE_BUILD_CHECKOUT_PATH": str(tmp_path)},
    )


@pytest.mark.parametrize(
    "label,gpus,nodes",
    [
        (
            "HunyuanVideo-1.5 T2V Default and CacheDiT Layerwise Offload",
            1,
            [
                "test_hunyuan_video_15_t2v_default[default]",
                "test_hunyuan_video_15_t2v_features[single_card_cachedit_layerwise]",
                "test_hunyuan_video_15_t2v_features[single_card_cpu_offload]",
            ],
        ),
        (
            "HunyuanVideo-1.5 T2V CacheDiT TP2 VAE2",
            2,
            ["test_hunyuan_video_15_t2v_features[parallel_cachedit_tp2_vae2]"],
        ),
    ],
)
def test_hunyuanvideo15_nightly_feature_allocation(label: str, gpus: int, nodes: list[str]) -> None:
    step = _find_step(label, AMD_NIGHTLY_PIPELINE)
    assert step["grade"] == "Blocking"
    assert step["agent_pool"] == f"mi300_{gpus}"
    (command,) = step["commands"]
    program, runner, cards, count, timeout, artifact, *args = split(command)
    assert (program, runner) == ("bash", ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh")
    assert (cards, count) == (str(gpus), str(len(nodes)))
    assert int(timeout.removesuffix("m")) < step["timeout_in_minutes"]
    assert step["artifact_paths"] == [f"artifacts/{artifact}/**/*"]
    assert args[:-2] == [f"tests/e2e/online_serving/test_hunyuan_video_15_expansion.py::{node}" for node in nodes]
    assert args[-2:] == ["-m", f"slow and diffusion and rocm and MI325 and cards_{gpus}"]


_NIGHTLY_SMOKES_PROMOTIONS = (
    ("LingBot-Video Dense CFG-off Smoke", 1, "LingBot CFG-off smoke", "UNUSED_ARTIFACT_DIR", "pytest -s -v"),
    (
        "Qwen-Image Official-Weight Smoke",
        1,
        "Qwen-Image official-weight smoke",
        "QWEN_IMAGE_ARTIFACT_DIR",
        "pytest -s -v",
    ),
    ("MiniMax-H3 Official T2VA Smoke", 1, "MiniMax-H3 T2VA smoke", "MINIMAX_H3_ARTIFACT_DIR", "pytest -s -v"),
)


@pytest.mark.parametrize("label,count,name,artifact_env,command_fragment", _NIGHTLY_SMOKES_PROMOTIONS)
@pytest.mark.parametrize(
    "scenario", ["pass", "skipped", "wrong-count", "zero-tests", "failure", "error", "pytest-failure", "timeout"]
)
def test_nightly_smokes_promotion_execution_guard(
    tmp_path: Path, label: str, count: int, name: str, artifact_env: str, command_fragment: str, scenario: str
) -> None:
    assert _find_step(label, AMD_NIGHTLY_PIPELINE)["grade"] == "Blocking"
    pytest_status = 1 if scenario == "pytest-failure" else 124 if scenario == "timeout" else 0
    timeout_status = 124 if scenario == "timeout" else None
    tests = 0 if scenario == "zero-tests" else count + int(scenario == "wrong-count")
    _assert_nightly_junit_guard(
        tmp_path,
        step_label=label,
        command_fragment=command_fragment,
        expected_message=f"Expected exactly {count} executed {name} tests",
        artifact_env=artifact_env,
        job_id_prefix="nightly-smokes-guard",
        pytest_status=pytest_status,
        tests=tests,
        skipped=int(scenario == "skipped"),
        failures=int(scenario == "failure"),
        errors=int(scenario == "error"),
        timeout_status=timeout_status,
        expected_status={"pass": 0, "pytest-failure": 1, "timeout": 124}.get(scenario, 5),
        extra_env={"BUILDKITE_BUILD_CHECKOUT_PATH": str(tmp_path)},
    )


def _assert_nightly_junit_guard(
    tmp_path: Path,
    *,
    pipeline_path: Path = AMD_NIGHTLY_PIPELINE,
    step_label: str,
    command_fragment: str,
    expected_message: str,
    artifact_env: str,
    job_id_prefix: str,
    pytest_status: int,
    tests: int,
    skipped: int,
    timeout_status: int | None,
    expected_status: int,
    failures: int = 0,
    errors: int = 0,
    collected_tests: int | None = None,
    extra_env: dict[str, str] | None = None,
) -> None:
    step = _find_step(step_label, pipeline_path)
    run_command = next(command for command in step["commands"] if command_fragment in command)
    assert expected_message in run_command

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()

    def write_executable(name: str, body: str) -> None:
        path = fake_bin / name
        path.write_text(f"#!/bin/bash\nset -euo pipefail\n{body}", encoding="utf-8")
        path.chmod(0o755)

    write_executable("rocminfo", "exit 0\n")
    write_executable(
        "python3",
        'if [[ "${1:-}" == "-" ]]; then cat >/dev/null; exit 0; fi\nexec "$REAL_PYTHON" "$@"\n',
    )
    write_executable("python", 'exec "$REAL_PYTHON" "$@"\n')
    write_executable(
        "timeout",
        'if [[ -n "${FAKE_TIMEOUT_STATUS:-}" ]]; then exit "$FAKE_TIMEOUT_STATUS"; fi\n'
        'while [[ "$1" != "pytest" ]]; do shift; done\nexec "$@"\n',
    )
    write_executable(
        "pytest",
        'xml_path=""\n'
        "collect_only=0\n"
        'for arg in "$@"; do\n'
        '  case "$arg" in\n'
        "    --collect-only) collect_only=1 ;;\n"
        '    --junitxml=*) xml_path="${arg#*=}" ;;\n'
        "  esac\n"
        "done\n"
        "if (( collect_only )); then\n"
        "  for ((i=0; i<FAKE_COLLECTED_TESTS; i++)); do\n"
        '    printf "tests/fake.py::test_%s\\n" "$i"\n'
        "  done\n"
        '  exit "$FAKE_PYTEST_STATUS"\n'
        "fi\n"
        'mkdir -p "$(dirname "$xml_path")"\n'
        'printf \'<testsuite tests="%s" skipped="%s" failures="0" errors="0"/>\\n\' \\\n'
        '  "$FAKE_JUNIT_TESTS" "$FAKE_JUNIT_SKIPPED" > "$xml_path"\n'
        'sed "s/failures=\\"0\\"/failures=\\"$FAKE_JUNIT_FAILURES\\"/; '
        's/errors=\\"0\\"/errors=\\"$FAKE_JUNIT_ERRORS\\"/" "$xml_path" > "$xml_path.tmp"\n'
        'mv "$xml_path.tmp" "$xml_path"\n'
        'echo "fake pytest status=$FAKE_PYTEST_STATUS"\n'
        'exit "$FAKE_PYTEST_STATUS"\n',
    )

    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{fake_bin}{os.pathsep}{env['PATH']}",
            "REAL_PYTHON": sys.executable,
            "VLLM_CI_DOCKER_DISABLED": "1",
            "VLLM_CI_REQUIRE_PERSISTENT_HF_CACHE": "0",
            "BUILDKITE_JOB_ID": f"{job_id_prefix}-{tmp_path.name}",
            "HF_HOME": str(tmp_path / "hf"),
            "FAKE_PYTEST_STATUS": str(pytest_status),
            "FAKE_JUNIT_TESTS": str(tests),
            "FAKE_JUNIT_SKIPPED": str(skipped),
            "FAKE_JUNIT_FAILURES": str(failures),
            "FAKE_JUNIT_ERRORS": str(errors),
            "FAKE_COLLECTED_TESTS": str(tests if collected_tests is None else collected_tests),
            "FAKE_TIMEOUT_STATUS": "" if timeout_status is None else str(timeout_status),
            "TEST_COMMANDS": run_command.replace("$$", "$"),
        }
    )
    env[artifact_env] = str(artifact_dir)
    if extra_env:
        env.update(extra_env)

    result = subprocess.run(
        ["bash", str(AMD_RUNNER)],
        cwd=Path.cwd(),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == expected_status, result.stdout + result.stderr


@pytest.mark.parametrize(
    (
        "pytest_status",
        "base_files",
        "customvoice_files",
        "voicedesign_files",
        "expected_status",
    ),
    [(0, 1, 1, 1, 0), (0, 1, 2, 0, 5), (0, 0, 1, 1, 5), (124, 0, 0, 0, 124)],
)
def test_qwen3_tts_perf_executes_evidence_guards_before_exit(
    tmp_path: Path,
    pytest_status: int,
    base_files: int,
    customvoice_files: int,
    voicedesign_files: int,
    expected_status: int,
) -> None:
    # Run the configured C1 command with benchmark result files supplied by a
    # stand-in for the GPU runner. The real runner's JUnit checks have their own suite.
    benchmark_dir = tmp_path / "benchmark-results"
    benchmark_dir.mkdir()
    counts = {
        "test_qwen3_tts_base": base_files,
        "test_qwen3_tts_customvoice": customvoice_files,
        "test_qwen3_tts_voicedesign": voicedesign_files,
    }
    for test_name, count in counts.items():
        for index in range(count):
            result_path = benchmark_dir / f"result_{test_name}_{index}.json"
            result_path.write_text("{}\n", encoding="utf-8")
    guard = tmp_path / ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh"
    guard.parent.mkdir(parents=True)
    guard.write_text(
        'shopt -s nullglob\nfiles=("$INPUT"/*.json)\n'
        'if ((${#files[@]})); then cp "${files[@]}" "$BENCHMARK_DIR/"; fi\nexit "$FAKE_STATUS"\n',
        encoding="utf-8",
    )
    job = _find_step("Qwen3-TTS C1 Latency Qualification", AMD_NIGHTLY_PIPELINE)
    (command,) = job["commands"]
    _, script, *args = split(command)
    result = subprocess.run(
        [sys.executable, str(Path(script).resolve()), *args],
        cwd=tmp_path,
        env={
            **os.environ,
            "BUILDKITE_BUILD_CHECKOUT_PATH": str(tmp_path),
            "INPUT": str(benchmark_dir),
            "FAKE_STATUS": str(pytest_status),
        },
        check=False,
    )
    assert result.returncode == expected_status


_LINGBOT_EXPANSION_NIGHTLY_JOBS = (
    (
        "LingBot-Video Dense Batch CFG",
        1,
        "rocm-lingbot-dense-batch-cfg",
        ("tests/e2e/online_serving/test_lingbot_video.py::test_batch_cfg_extra_params",),
    ),
    (
        "LingBot-Video Dense Image and Video Modes",
        2,
        "rocm-lingbot-dense-modes",
        (
            "tests/e2e/online_serving/test_lingbot_video.py::test_text_to_image_001",
            "tests/e2e/online_serving/test_lingbot_video.py::test_video_generation_modes_001",
        ),
    ),
    (
        "LingBot-Video MoE Image and Video Modes",
        2,
        "rocm-lingbot-moe-modes",
        (
            "tests/e2e/online_serving/test_lingbot_video_moe.py::test_text_to_image_moe",
            "tests/e2e/online_serving/test_lingbot_video_moe.py::test_video_generation_modes_moe",
        ),
    ),
    (
        "LingBot-Video MoE Layerwise and CPU Offload",
        2,
        "rocm-lingbot-moe-offload",
        (
            "tests/e2e/online_serving/test_lingbot_video_offload.py::test_text_to_video_moe_layerwise_offload",
            "tests/e2e/online_serving/test_lingbot_video_offload.py::test_text_to_video_moe_cpu_offload",
        ),
    ),
)


@pytest.mark.parametrize(("label", "expected_count", "artifact_slug", "nodes"), _LINGBOT_EXPANSION_NIGHTLY_JOBS)
def test_lingbot_expansion_has_separate_blocking_nightly_jobs(
    label: str,
    expected_count: int,
    artifact_slug: str,
    nodes: tuple[str, ...],
) -> None:
    step = _find_step(label, AMD_NIGHTLY_PIPELINE)

    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert step["timeout_in_minutes"] == 90
    assert step["source_file_dependencies"] == "diffusion_lingbot_function"
    assert step["artifact_paths"] == [f"artifacts/{artifact_slug}/**/*"]
    assert "retry" not in step
    assert len(step["commands"]) == 1
    assert split(step["commands"][0]) == [
        "bash",
        ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh",
        "1",
        str(expected_count),
        "75m",
        artifact_slug,
        *nodes,
        "-m",
        "slow and diffusion and rocm and MI325 and cards_1",
    ]

    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        assert label not in pipeline_path.read_text(encoding="utf-8")


def test_lingbot_expansion_source_dependencies_include_runner_guards() -> None:
    dependencies = yaml.safe_load(AMD_SOURCE_DEPENDENCIES.read_text(encoding="utf-8"))["source_file_dependencies"]

    for script in ("run-rocm-diffusion-nightly.sh", "assert-pytest-collection.sh"):
        assert f".buildkite/amd/scripts/{script}" in dependencies["diffusion_lingbot_function"]


def test_minimax_h3_ref2va_partition_is_one_blocking_nightly_job() -> None:
    label = "MiniMax-H3 Ref2VA Partition DP2 DLO"
    step = _find_step(label, AMD_NIGHTLY_PIPELINE)

    assert step["agent_pool"] == "mi300_2"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert step["timeout_in_minutes"] == 120
    assert step["source_file_dependencies"] == "diffusion_minimax_h3_function"
    assert step["env"] == {
        "VLLM_ROCM_USE_AITER": "1",
        "DIFFUSION_ATTENTION_BACKEND": "FLASH_ATTN",
    }
    assert step["artifact_paths"] == ["artifacts/rocm-minimax-h3-ref2va-partition/**/*"]
    assert "retry" not in step
    assert len(step["commands"]) == 1
    assert split(step["commands"][0]) == [
        "bash",
        ".buildkite/amd/scripts/run-rocm-diffusion-nightly.sh",
        "2",
        "1",
        "105m",
        "rocm-minimax-h3-ref2va-partition",
        "tests/e2e/online_serving/minimax_h3/test_minimax_h3_dlo_dp2_fl2va_ref2va.py::test_minimax_h3_ref2va_partition",
        "-m",
        "full_model and diffusion and rocm and MI325 and cards_2",
    ]

    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        assert label not in pipeline_path.read_text(encoding="utf-8")


def test_minimax_h3_ref2va_partition_source_dependencies_include_runner_guards() -> None:
    dependencies = yaml.safe_load(AMD_SOURCE_DEPENDENCIES.read_text(encoding="utf-8"))["source_file_dependencies"]

    for script in ("run-rocm-diffusion-nightly.sh", "assert-pytest-collection.sh"):
        assert f".buildkite/amd/scripts/{script}" in dependencies["diffusion_minimax_h3_function"]


def test_minicpmo_duplex_function_is_one_blocking_nightly_job() -> None:
    step = _find_step("MiniCPM-o 4.5 Duplex Function", AMD_NIGHTLY_PIPELINE)
    assert step["grade"] == "Blocking"
    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["timeout_in_minutes"] == 180
    commands = "\n".join(step["commands"])
    marker = "full_model and omni and rocm and MI325 and cards_1"
    assert marker in commands
    assert "--run-level full_model" in commands
    assert "--collect-only" in commands
    assert "exit 5" in commands
    assert "pytest.xml" in commands
    nodes = (
        "test_duplex_admission_and_expiry_reaper",
        "test_duplex_soft_interrupt",
        "test_duplex_server_vad_hard_interrupt",
        "test_window_continuous_input[basic-False-three-stage-single-gpu]",
        "test_window_continuous_input[context-False-three-stage-single-gpu]",
        "test_window_continuous_input[context-True-three-stage-single-gpu]",
    )
    for node in nodes:
        assert commands.count(node) == 2
    assert commands.count("--shard-id=0") == 2
    assert commands.count("--num-shards=1") == 2
    assert "Expected exactly $${#nodes[@]} MiniCPM-o duplex nodes" in commands
    assert "Expected exactly six executed MiniCPM-o duplex tests" in commands
    nightly = AMD_NIGHTLY_PIPELINE.read_text(encoding="utf-8")
    assert nightly.count('label: "MiniCPM-o 4.5 Duplex Function"') == 1
    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        text = pipeline_path.read_text(encoding="utf-8")
        assert "MiniCPM-o 4.5 Duplex Function" not in text


def test_qwen_image_expansion_has_separate_blocking_card_jobs() -> None:
    one = _find_step("Qwen-Image Expansion 1 GPU", AMD_NIGHTLY_PIPELINE)
    two = _find_step("Qwen-Image Expansion 2 GPU", AMD_NIGHTLY_PIPELINE)
    cases = (
        (
            one,
            "mi300_1",
            "slow and diffusion and rocm and MI325 and cards_1",
            "artifacts/rocm-qwen-image-expansion-1gpu/**/*",
            (
                "cpu_offload",
                "step_execution",
                "cache_tea_cache",
                "layerwise_offload",
            ),
            "Expected exactly four executed Qwen-Image expansion 1-GPU tests",
        ),
        (
            two,
            "mi300_2",
            "slow and diffusion and rocm and MI325 and cards_2",
            "artifacts/rocm-qwen-image-expansion-2gpu/**/*",
            (
                "ulysses_2",
                "ring_2",
                "cfg_parallel_2",
                "vae_patch_parallel_2",
                "parallel_hsdp",
            ),
            "Expected exactly five executed Qwen-Image expansion 2-GPU tests",
        ),
    )
    for step, agent_pool, marker, artifact_path, nodes, expected_message in cases:
        assert step["grade"] == "Blocking"
        assert step["agent_pool"] == agent_pool
        assert step["mirror_hardwares"] == ["amdproduction"]
        assert step["timeout_in_minutes"] == 180
        assert step["source_file_dependencies"] == "diffusion_qwen_image_function"
        assert step["env"]["DIFFUSION_ATTENTION_BACKEND"] == "TORCH_SDPA"
        assert step["artifact_paths"] == [artifact_path]
        commands = "\n".join(step["commands"])
        assert marker in commands
        assert "--run-level full_model" in commands
        assert "--collect-only" in commands
        assert "exit 5" in commands
        assert "pytest.xml" in commands
        for node in nodes:
            assert commands.count(f"test_qwen_image[{node}]") == 2
        assert commands.count("--shard-id=0") == 2
        assert commands.count("--num-shards=1") == 2
        assert "Expected exactly $${#nodes[@]} Qwen-Image expansion" in commands
        assert expected_message in commands
    nightly = AMD_NIGHTLY_PIPELINE.read_text(encoding="utf-8")
    assert nightly.count('label: "Qwen-Image Expansion 1 GPU"') == 1
    assert nightly.count('label: "Qwen-Image Expansion 2 GPU"') == 1
    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        text = pipeline_path.read_text(encoding="utf-8")
        assert "Qwen-Image Expansion 1 GPU" not in text
        assert "Qwen-Image Expansion 2 GPU" not in text


_QWEN25_OMNI_NODES = (
    "tests/e2e/online_serving/test_qwen2_5_omni_expansion.py::test_mix_to_text_audio_001[omni_server0]",
    "tests/e2e/online_serving/test_qwen2_5_omni_expansion.py::test_audio_in_video_boundaries[False-omni_server0]",
    "tests/e2e/online_serving/test_qwen2_5_omni_expansion.py::test_audio_in_video_boundaries[True-omni_server0]",
    "tests/e2e/online_serving/test_qwen2_5_omni_expansion.py::test_text_to_text_001[omni_server0]",
    "tests/e2e/online_serving/test_qwen2_5_omni_expansion.py::test_speaker_001[Chelsie-omni_server0]",
    "tests/e2e/online_serving/test_qwen2_5_omni_expansion.py::test_speaker_001[ETHAN-omni_server0]",
    "tests/e2e/offline_inference/test_qwen2_5_omni_expansion.py::test_mix_to_audio[omni_runner0-rocm]",
    "tests/e2e/offline_inference/test_qwen2_5_omni_expansion.py::test_text_to_text[omni_runner0-rocm]",
)


def test_qwen25_omni_merge_selects_eight_marked_nodes() -> None:
    """MERGE runs exactly the eight marked two-card ROCm cases."""
    step = _find_step("Omni Model Test Qwen2-5-Omni", AMD_MERGE_PIPELINE)
    command = "\n".join(step["commands"])

    assert step["agent_pool"] == "mi300_2"
    assert step["grade"] == "NonBlocking"
    assert step["timeout_in_minutes"] == 180
    assert step["artifact_paths"] == ["artifacts/rocm-qwen25-omni-merge/**/*"]
    assert command.count("slow and rocm and MI325 and cards_2") == 2
    assert "tests/e2e/*/" not in command
    assert "timeout --signal=TERM --kill-after=2m 165m" in command
    assert "--shard-id=0 --num-shards=1" in command
    assert "PIPESTATUS[0]" in command
    assert "collection.log" in command
    assert "pytest.xml" in command
    assert "pytest.log" in command
    assert "pytest-summary.txt" in command
    assert "Expected exactly eight executed Qwen2.5-Omni MERGE tests" in command
    for node in _QWEN25_OMNI_NODES:
        assert node in command
    assert command.count("test_qwen2_5_omni_expansion.py::") == len(_QWEN25_OMNI_NODES)

    source = Path("tests/e2e/online_serving/test_qwen2_5_omni_expansion.py").read_text(encoding="utf-8")
    text_test_marks = source.split("def test_text_to_text_001", maxsplit=1)[0].rsplit("@pytest.mark.slow", maxsplit=1)[
        1
    ]
    assert '@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=2)' in text_test_marks


def test_wan22_function_has_separate_blocking_card_jobs() -> None:
    one = _find_step("Wan2.2 Function 1 GPU", AMD_NIGHTLY_PIPELINE)
    two = _find_step("Wan2.2 Function 2 GPU", AMD_NIGHTLY_PIPELINE)
    cases = (
        (
            one,
            "mi300_1",
            "full_model and diffusion and rocm and MI325 and cards_1",
            "artifacts/rocm-wan22-function-1gpu/**/*",
            (
                "t2v_cpu_offload",
                "i2v_cpu_offload",
                "ti2v_cpu_offload",
                "cuda_t2v_cache_dit",
                "cuda_i2v_cache_dit",
                "cuda_ti2v_cache_dit",
            ),
            "Expected exactly six executed Wan2.2 function 1-GPU tests",
        ),
        (
            two,
            "mi300_2",
            "full_model and diffusion and rocm and MI325 and cards_2",
            "artifacts/rocm-wan22-function-2gpu/**/*",
            (
                "cuda_t2v_cfg_parallel",
                "cuda_t2v_ulysses_sp",
                "cuda_t2v_tp_vae_patch",
                "cuda_t2v_hsdp",
                "cuda_t2v_ring_atten",
                "cuda_i2v_cfg_parallel",
                "cuda_i2v_ulysses_sp",
                "cuda_i2v_tp_vae_patch",
                "cuda_i2v_hsdp",
                "cuda_i2v_ring_atten",
                "cuda_ti2v_cfg_parallel",
                "cuda_ti2v_ulysses_sp",
                "cuda_ti2v_tp_vae_patch",
                "cuda_ti2v_hsdp",
                "cuda_ti2v_ring_atten",
            ),
            "Expected exactly fifteen executed Wan2.2 function 2-GPU tests",
        ),
    )
    for step, agent_pool, marker, artifact_path, nodes, expected_message in cases:
        assert step["grade"] == "Blocking"
        assert step["agent_pool"] == agent_pool
        assert step["mirror_hardwares"] == ["amdproduction"]
        assert step["timeout_in_minutes"] == 180
        assert step["source_file_dependencies"] == "diffusion_wan22_function"
        assert step["env"]["DIFFUSION_ATTENTION_BACKEND"] == "TORCH_SDPA"
        assert step["artifact_paths"] == [artifact_path]
        commands = "\n".join(step["commands"])
        assert marker in commands
        assert "--run-level full_model" in commands
        assert "--collect-only" in commands
        assert "exit 5" in commands
        assert "pytest.xml" in commands
        for node in nodes:
            assert commands.count(f"test_wan22_diffusion_features[{node}]") == 2
        assert commands.count("--shard-id=0") == 2
        assert commands.count("--num-shards=1") == 2
        assert "Expected exactly $${#nodes[@]} Wan2.2 function" in commands
        assert expected_message in commands
    nightly = AMD_NIGHTLY_PIPELINE.read_text(encoding="utf-8")
    assert nightly.count('label: "Wan2.2 Function 1 GPU"') == 1
    assert nightly.count('label: "Wan2.2 Function 2 GPU"') == 1
    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        text = pipeline_path.read_text(encoding="utf-8")
        assert "Wan2.2 Function 1 GPU" not in text
        assert "Wan2.2 Function 2 GPU" not in text


def test_qwen3_omni_shm_leak_is_a_separate_blocking_merge_job() -> None:
    blocking_step = _find_step("Omni Model Test Qwen3-Omni", AMD_MERGE_PIPELINE)
    shm_path = "tests/e2e/online_serving/test_qwen3_omni_shm_leak.py"
    blocking_commands = "\n".join(blocking_step["commands"])

    assert blocking_step["agent_pool"] == "mi300_2"
    assert blocking_step["grade"] == "Blocking"
    assert "assert-pytest-collection.sh 10" in blocking_commands
    assert shm_path not in blocking_commands
    assert "test_qwen3_omni_colocate_async.py" not in blocking_commands

    step = _find_step("Qwen3-Omni SHM Leak Test", AMD_MERGE_PIPELINE)
    commands = "\n".join(step["commands"])

    assert step["agent_pool"] == "mi300_2"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert step["timeout_in_minutes"] == 50
    assert step["artifact_paths"] == ["artifacts/rocm-qwen3-omni-shm-leak/**/*"]
    assert commands.count(shm_path) == 2
    assert commands.count("--shard-id=0 --num-shards=1") == 2
    assert "assert-pytest-collection.sh 1" in commands
    assert "timeout --signal=TERM --kill-after=2m 45m" in commands
    assert "PIPESTATUS[0]" in commands
    assert "pytest.xml" in commands
    assert "pytest.log" in commands
    assert "pytest-summary.txt" in commands
    assert "Expected exactly one executed Qwen3-Omni SHM leak test" in commands


_QWEN3_OMNI_READY_NODES = (
    "tests/e2e/online_serving/test_qwen3_omni.py::test_mix_to_text_audio_001[default-rocm]",
    "tests/e2e/online_serving/test_qwen3_omni.py::test_text_to_text_001[default-rocm]",
    "tests/e2e/online_serving/test_qwen3_omni.py::test_thinker_prefix_caching_text_output[default]",
    "tests/e2e/online_serving/test_qwen3_omni.py::test_thinker_prefix_caching_audio_output[default]",
    "tests/e2e/online_serving/test_qwen3_omni.py::"
    "test_thinker_prefix_caching_async_chunk_identical[prefix_cache_async_chunk]",
    "tests/e2e/online_serving/test_qwen3_omni.py::"
    "test_thinker_prefix_caching_async_chunk_shared_image_prefix[prefix_cache_async_chunk]",
    "tests/e2e/online_serving/test_qwen3_omni.py::test_batched_completions_text[default-rocm]",
    "tests/e2e/online_serving/test_qwen3_omni.py::test_batched_completions_audio_out[default-rocm]",
)


def test_qwen3_omni_ready_selects_eight_core_model_nodes() -> None:
    """READY runs the online core_model cases only, and only on two MI325 cards."""
    step = _find_step("Omni Model Test Qwen3-Omni", AMD_READY_PIPELINE)
    command = "\n".join(step["commands"])

    assert step["agent_pool"] == "mi300_2"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert step["timeout_in_minutes"] == 25
    assert step["artifact_paths"] == ["artifacts/rocm-qwen3-omni-ready/**/*"]
    assert "test_qwen3_omni_thinking.py" not in command
    assert "offline_inference" not in command
    selector = "core_model and rocm and MI325 and cards_2 and not nvidia_only"
    assert command.count(selector) == 2
    assert command.count("--shard-id=0 --num-shards=1") == 2
    assert "timeout --signal=TERM --kill-after=2m 20m" in command
    assert "PIPESTATUS[0]" in command
    assert "pytest.xml" in command
    assert "pytest.log" in command
    assert "pytest-summary.txt" in command
    assert "Expected exactly 8 executed Qwen3-Omni READY tests" in command
    for node in _QWEN3_OMNI_READY_NODES:
        assert node in command
    assert command.count("tests/e2e/online_serving/test_qwen3_omni.py::") == len(_QWEN3_OMNI_READY_NODES)


def test_entrypoints_full_nightly_splits_qwen_and_bagel_without_skips() -> None:
    group = _find_group(":full_moon: Entrypoints Full MI300 Nightly", AMD_NIGHTLY_PIPELINE)
    assert [step["label"] for step in group["steps"]] == [
        "Qwen3-Omni Duplex Playback",
        "BAGEL Sleep Mode",
    ]

    for (
        label,
        node,
        expected_count,
        dependency_key,
        artifacts,
        _artifact_env,
        expected_message,
    ) in ENTRYPOINTS_FULL_NIGHTLY_JOBS:
        step = _find_step(label, AMD_NIGHTLY_PIPELINE)
        assert step["agent_pool"] == "mi300_2"
        assert step["mirror_hardwares"] == ["amdproduction"]
        assert step["grade"] == "Blocking"
        assert step["timeout_in_minutes"] == 180
        assert step["source_file_dependencies"] == dependency_key
        assert step["artifact_paths"] == [artifacts]
        assert "retry" not in step

        commands = "\n".join(step["commands"])
        assert commands.count(node) == 2
        assert commands.count(ENTRYPOINTS_FULL_SELECTOR) == 2
        assert commands.count("--run-level full_model") == 2
        assert commands.count("--shard-id=0 --num-shards=1") == 2
        assert f"assert-pytest-collection.sh {expected_count}" in commands
        assert "timeout --signal=TERM --kill-after=2m 165m" in commands
        assert "PIPESTATUS[0]" in commands
        assert expected_message in commands
        for artifact_name in ("collection.log", "pytest.xml", "pytest.log", "pytest-summary.txt"):
            assert artifact_name in commands
        for selector in _marker_expressions(step):
            assert selector == ENTRYPOINTS_FULL_SELECTOR
            for cuda_marker in ("cuda", "L4", "H100", "B200"):
                assert re.search(rf"\b{cuda_marker}\b", selector) is None

    combined_commands = "\n".join(command for step in group["steps"] for command in step["commands"])
    assert "TestBagelCoordinatedSleepMode" not in combined_commands
    assert "test_coordinated_cross_device" not in combined_commands
    for pipeline_path in (AMD_READY_PIPELINE, AMD_MERGE_PIPELINE):
        text = pipeline_path.read_text(encoding="utf-8")
        for label, *_rest in ENTRYPOINTS_FULL_NIGHTLY_JOBS:
            assert label not in text


def test_entrypoints_full_nightly_uses_focused_source_dependencies() -> None:
    registry = _load_yaml(AMD_SOURCE_DEPENDENCIES)["source_file_dependencies"]

    def flatten_paths(items: list) -> set[str]:
        paths: set[str] = set()
        for item in items:
            if isinstance(item, list):
                paths.update(flatten_paths(item))
            else:
                paths.add(item)
        return paths

    qwen_paths = flatten_paths(registry["omni_qwen3_omni_duplex_playback_function"])
    assert {
        "tests/entrypoints/openai_api/test_qwen3_omni_realtime_websocket.py",
        "tests/e2e/online_serving/helpers/minicpmo_4_5_duplex.py",
        "tests/assets/minicpmo_4_5/",
        "vllm_omni/deploy/qwen3_omni_duplex.yaml",
        "vllm_omni/engine/duplex/",
        "vllm_omni/model_executor/models/qwen3_omni/",
    } <= qwen_paths

    bagel_paths = flatten_paths(registry["omni_bagel_sleep_function"])
    assert {
        "tests/entrypoints/test_omni_sleep_mode.py",
        "vllm_omni/deploy/bagel_single_stage.yaml",
        "vllm_omni/diffusion/models/bagel/",
        "vllm_omni/diffusion/worker/diffusion_worker.py",
        "vllm_omni/entrypoints/async_omni.py",
        "vllm_omni/model_executor/models/bagel/",
        "vllm_omni/model_executor/stage_input_processors/bagel.py",
    } <= bagel_paths

    for paths in (qwen_paths, bagel_paths):
        assert "tests/entrypoints/" not in paths
        assert "vllm_omni/entrypoints/" not in paths


def test_qwen_duplex_rocm_mark_covers_the_whole_playback_class() -> None:
    source = Path("tests/entrypoints/openai_api/test_qwen3_omni_duplex_playback.py").read_text(encoding="utf-8")
    assert (
        '@hardware_test(res={"cuda": ["H100", "B200"], "rocm": "MI325"}, num_cards=2)\nclass TestQwen3OmniDuplexPlayback:'
    ) in source
    # The class mark already selects the full_model method on ROCm.
    assert '@hardware_test(res={"rocm": "MI325"}, num_cards=2)' not in source


_MINICPMO_READY_MARKER = "core_model and omni and rocm and MI325 and cards_1"
_MINICPMO_READY_JOBS = (
    (
        "ROCm · MiniCPM-o 4.5 Offline Coverage",
        30,
        "20m",
        "artifacts/rocm-minicpmo-45-offline",
        (
            "tests/e2e/offline_inference/test_minicpmo_4_5.py::test_text_to_text[omni_runner0]",
            "tests/e2e/offline_inference/test_minicpmo_4_5.py::test_mix_to_audio[omni_runner0]",
        ),
        "exactly two executed MiniCPM-o offline tests",
    ),
    (
        "ROCm · MiniCPM-o 4.5 Online Coverage",
        30,
        "20m",
        "artifacts/rocm-minicpmo-45-online",
        (
            "tests/e2e/online_serving/test_minicpmo_4_5.py::test_text_to_text_001[async_chunk]",
            "tests/e2e/online_serving/test_minicpmo_4_5.py::test_text_to_text_001[turn_async_chunk]",
            "tests/e2e/online_serving/test_minicpmo_4_5.py::test_mix_to_text_audio_001[async_chunk]",
        ),
        "exactly three executed MiniCPM-o online tests",
    ),
    (
        "ROCm · MiniCPM-o 4.5 Duplex Coverage",
        45,
        "35m",
        "artifacts/rocm-minicpmo-45-duplex",
        (
            "tests/e2e/online_serving/test_minicpmo_4_5_duplex.py::"
            "test_duplex_websocket_protocol_smoke[three-stage-single-gpu]",
            "tests/e2e/online_serving/test_minicpmo_4_5_duplex_client_live.py::"
            "test_duplex_client_live_session[three-stage-single-gpu]",
        ),
        "exactly two executed MiniCPM-o duplex tests",
    ),
)


def test_minicpmo_ready_jobs_select_marked_core_model_nodes() -> None:
    """READY blocks on the CUDA core_model cases, selected by an explicit ROCm mark."""
    for label, timeout, command_timeout, artifact, nodes, junit_message in _MINICPMO_READY_JOBS:
        step = _find_step(label, AMD_READY_PIPELINE)
        command = "\n".join(step["commands"])

        assert step["agent_pool"] == "mi300_1"
        assert step["grade"] == "Blocking"
        assert step["timeout_in_minutes"] == timeout
        assert step["artifact_paths"] == [f"{artifact}/**/*"]
        assert f"--kill-after=1m {command_timeout}" in command
        assert _MINICPMO_READY_MARKER in command
        # The public client waits for a model-generated turn terminator.
        run_level = "advanced_model" if label == "ROCm · MiniCPM-o 4.5 Duplex Coverage" else "core_model"
        assert f"--run-level {run_level}" in command
        assert command.count("--shard-id=0 --num-shards=1") == 2
        assert "test_minicpmo_4_5_duplex_concurrency.py" not in command
        assert "test_minicpmo_4_5_ready.json" not in command
        assert "test_minicpmo_4_5_duplex_expansion.py" not in command
        assert junit_message in command
        assert "--junitxml=" in command
        assert "pytest.log" not in command
        assert "pytest-summary.txt" not in command
        assert "PIPESTATUS" not in command
        assert "tee " not in command
        for node in nodes:
            assert command.count(node) == 2


_MINICPMO_MERGE_JOBS = (
    (
        "MERGE · MiniCPM-o 4.5 Offline",
        "artifacts/rocm-minicpmo-45-merge-offline",
        (
            "tests/e2e/offline_inference/test_minicpmo_4_5.py::test_text_to_text[omni_runner0]",
            "tests/e2e/offline_inference/test_minicpmo_4_5.py::test_mix_to_audio[omni_runner0]",
        ),
    ),
    (
        "MERGE · MiniCPM-o 4.5 Online",
        "artifacts/rocm-minicpmo-45-merge-online",
        (
            "tests/e2e/online_serving/test_minicpmo_4_5.py::test_text_to_text_001[async_chunk]",
            "tests/e2e/online_serving/test_minicpmo_4_5.py::test_text_to_text_001[turn_async_chunk]",
            "tests/e2e/online_serving/test_minicpmo_4_5.py::test_mix_to_text_audio_001[async_chunk]",
        ),
    ),
    (
        "MERGE · MiniCPM-o 4.5 Duplex",
        "artifacts/rocm-minicpmo-45-merge-duplex",
        (
            "tests/e2e/online_serving/test_minicpmo_4_5_duplex.py::"
            "test_duplex_websocket_protocol_smoke[three-stage-single-gpu]",
            "tests/e2e/online_serving/test_minicpmo_4_5_duplex_client_live.py::"
            "test_duplex_client_live_session[three-stage-single-gpu]",
        ),
    ),
)


_MINICPMO_MERGE_ADVANCED_MARKER = "advanced_model and omni and rocm and MI325 and cards_1"


def test_minicpmo_merge_jobs_repeat_the_ready_nodes() -> None:
    """Offline and online MERGE reuse READY's nodes at advanced_model.

    Duplex stays the READY core smoke. Changing that YAML marker would not
    create advanced duplex coverage.
    """
    advanced_jobs = _MINICPMO_MERGE_JOBS[:2]
    duplex_job = _MINICPMO_MERGE_JOBS[2]
    for label, artifact, nodes in advanced_jobs:
        step = _find_step(label, AMD_MERGE_PIPELINE)
        command = "\n".join(step["commands"])
        assert step["agent_pool"] == "mi300_1"
        assert step["grade"] == "Blocking"
        assert step["mirror_hardwares"] == ["amdproduction"]
        assert step["artifact_paths"] == [f"{artifact}/**/*"]
        assert _MINICPMO_MERGE_ADVANCED_MARKER in command
        assert "--run-level advanced_model" in command
        assert "--run-level core_model" not in command
        assert _MINICPMO_READY_MARKER not in command
        assert "test_minicpmo_4_5_duplex_concurrency.py" not in command
        assert "--junitxml=" in command
        for node in nodes:
            assert command.count(node) == 2

    label, artifact, nodes = duplex_job
    step = _find_step(label, AMD_MERGE_PIPELINE)
    command = "\n".join(step["commands"])
    assert step["grade"] == "Blocking"
    assert step["artifact_paths"] == [f"{artifact}/**/*"]
    assert _MINICPMO_READY_MARKER in command
    assert "--run-level core_model" in command
    assert "advanced_model" not in command
    assert "test_minicpmo_4_5_duplex_concurrency.py" not in command
    for node in nodes:
        assert command.count(node) == 2

    ready_labels = {label for label, *_rest in _MINICPMO_READY_JOBS}
    merge_labels = {label for label, *_rest in _MINICPMO_MERGE_JOBS}
    assert ready_labels.isdisjoint(merge_labels)
    ready = _find_step("ROCm · MiniCPM-o 4.5 Offline Coverage", AMD_READY_PIPELINE)
    assert "--run-level core_model" in "\n".join(ready["commands"])


def test_minicpmo_ready_core_model_cases_declare_mi325() -> None:
    """The selected cases carry MI325 so a one-card CUDA mark is not the selector."""
    cases = {
        "tests/e2e/offline_inference/test_minicpmo_4_5.py": (
            "def test_text_to_text(",
            "def test_mix_to_audio(",
        ),
        "tests/e2e/online_serving/test_minicpmo_4_5.py": (
            "def test_text_to_text_001(",
            "def test_mix_to_text_audio_001(",
        ),
        "tests/e2e/online_serving/test_minicpmo_4_5_duplex.py": ("def test_duplex_websocket_protocol_smoke(",),
        "tests/e2e/online_serving/test_minicpmo_4_5_duplex_client_live.py": ("def test_duplex_client_live_session(",),
    }
    for path, functions in cases.items():
        source = Path(path).read_text(encoding="utf-8")
        for function_name in functions:
            head, _, _ = source.partition(function_name)
            assert '"rocm": "MI325"' in head[-300:]


_WAN22_READY_MARKER = "core_model and diffusion and rocm and MI325 and cards_1"
_WAN22_READY_NODE = "tests/e2e/online_serving/test_wan22_t2v.py::test_text_to_video_001[default0]"


def test_wan22_ready_fail_closes_on_the_one_card_rocm_node() -> None:
    """READY keeps the blocking 40-minute Wan2.2 job and rejects the NPU param.

    Both params use id ``default``. Pytest 9 names them ``default0`` (CUDA/ROCm,
    one card) and ``default1`` (NPU, two cards) in source order.
    """
    step = _find_step("Diffusion · Wan22 Test", AMD_READY_PIPELINE)
    command = "\n".join(step["commands"])

    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert "timeout_in_minutes" not in step
    assert "timeout 40m" in command
    assert _marker_expressions(step) == [_WAN22_READY_MARKER, _WAN22_READY_MARKER]
    assert command.count('--run-level "core_model"') == 2
    assert "advanced_model" not in command
    assert command.count(_WAN22_READY_NODE) == 1
    assert "test_text_to_video_001[default1]" not in command
    assert "default1" not in command
    assert "diff -u /tmp/wan22-ready-expected.txt /tmp/wan22-ready-collected.txt" in command

    merge_online = _find_step("Diffusion · Wan22 Online Test", AMD_MERGE_PIPELINE)
    merge_markers = _marker_expressions(merge_online)
    assert merge_markers
    assert all("advanced_model" in marker and "core_model" not in marker for marker in merge_markers)
    assert "tests/e2e/online_serving/test_wan22_t2v.py" in "\n".join(merge_online["commands"])


_ENGINE_ABORT_READY_MARKER = "core_model and omni and rocm and MI325 and cards_1"
_ENGINE_ABORT_READY_NODE = "tests/engine/test_async_omni_engine_abort.py::test_abort"


def test_engine_abort_ready_pins_the_mi325_node() -> None:
    """READY fail-closes on the existing one-card ROCm abort case."""
    step = _find_step("Engine Test", AMD_READY_PIPELINE)
    command = "\n".join(step["commands"])

    assert step["grade"] == "Blocking"
    assert "timeout 15m" in command
    assert _marker_expressions(step) == [
        _ENGINE_ABORT_READY_MARKER,
        _ENGINE_ABORT_READY_MARKER,
    ]
    assert command.count(_ENGINE_ABORT_READY_NODE) == 1
    assert "diff -u /tmp/engine-abort-ready-expected.txt" in command


_QWEN3_TTS_READY_MARKER = "core_model and tts and rocm and MI325 and cards_1"
_QWEN3_TTS_READY_NODES = (
    "tests/e2e/online_serving/test_qwen3_tts_customvoice.py::test_cached_predictor_streaming_audio[omni_server0]",
    "tests/e2e/online_serving/test_qwen3_tts_customvoice.py::test_default_cuda_graph_startup[async_chunk]",
    "tests/e2e/online_serving/test_qwen3_tts_customvoice.py::test_text_to_audio_001[async_chunk]",
    "tests/e2e/online_serving/test_qwen3_tts_customvoice.py::test_text_to_audio_002[async_chunk]",
    "tests/e2e/online_serving/test_qwen3_tts_customvoice.py::test_run_stage_chain_returns_speech[omni_server0]",
    "tests/e2e/online_serving/test_qwen3_tts_customvoice.py::"
    "test_run_rejects_edited_stage_input_and_keeps_serving[edit0-omni_server0]",
    "tests/e2e/online_serving/test_qwen3_tts_customvoice.py::"
    "test_run_rejects_edited_stage_input_and_keeps_serving[edit1-omni_server0]",
    "tests/e2e/online_serving/test_qwen3_tts_customvoice.py::test_run_stage_chain_across_single_stage_servers",
)
_QWEN3_TTS_CUSTOMVOICE = Path("tests/e2e/online_serving/test_qwen3_tts_customvoice.py")


def test_qwen3_tts_ready_pins_selected_customvoice_core_nodes() -> None:
    """READY fail-closes on the existing one-card CustomVoice core cases."""
    step = _find_step("Qwen3-TTS E2E Test", AMD_READY_PIPELINE)
    command = "\n".join(step["commands"])
    source = _QWEN3_TTS_CUSTOMVOICE.read_text(encoding="utf-8")

    assert step["grade"] == "Blocking"
    assert "timeout 50m" in command
    assert _marker_expressions(step) == [
        _QWEN3_TTS_READY_MARKER,
        _QWEN3_TTS_READY_MARKER,
        "core_model and rocm and cards_1",
        "core_model and rocm and cards_1",
    ]
    for node in _QWEN3_TTS_READY_NODES:
        assert command.count(node) == 1
    assert "diff -u /tmp/qwen3-tts-ready-expected.txt" in command
    assert source.count('"rocm": "MI325"') == 7


_CUSTOMVOICE_MERGE_LABEL = "Qwen3-TTS CustomVoice E2E Test · Shard %N/%t"
_CUSTOMVOICE_QUARANTINE_LABEL = "Qwen3-TTS CustomVoice async_chunk Test (quarantined)"
_CUSTOMVOICE_MERGE_NODES = (
    "tests/e2e/online_serving/test_qwen3_tts_customvoice.py::test_default_cuda_graph_startup[async_chunk]",
    "tests/e2e/online_serving/test_qwen3_tts_customvoice.py::test_text_to_audio_002[async_chunk]",
    "tests/e2e/offline_inference/test_qwen3_tts_customvoice.py::test_text_to_audio_001[no_cuda_graph]",
    "tests/e2e/online_serving/test_qwen3_tts_customvoice.py::test_text_to_audio_001[async_chunk]",
)


def test_customvoice_merge_restores_async_chunk_to_the_blocking_shard() -> None:
    """The async_chunk speech node is the fourth blocking MERGE shard.

    The command leaves five minutes for Buildkite cleanup and fails closed if
    the selected node does not execute. The speech helper still transcribes at
    advanced_model.
    """
    step = _find_step(_CUSTOMVOICE_MERGE_LABEL, AMD_MERGE_PIPELINE)
    command = "\n".join(step["commands"])
    pipeline = _load_yaml(AMD_MERGE_PIPELINE)
    labels = [item.get("label") for item in _walk_steps(pipeline["steps"])]
    source = _QWEN3_TTS_CUSTOMVOICE.read_text(encoding="utf-8")
    function = source.split("def test_text_to_audio_001", 1)[1].split("\ndef ", 1)[0]
    assertions = Path("tests/helpers/assertions.py").read_text(encoding="utf-8")
    speech = assertions.split("def assert_audio_speech_response", 1)[1].split("\ndef ", 1)[0]
    body = command.split("TESTS=(", 1)[1].split(")", 1)[0]
    quoted = tuple(re.findall(r'"(tests/[^"]+)"', body))

    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["depends_on"] == "amd-build"
    assert step["grade"] == "Blocking"
    assert step["parallelism"] == 4
    assert step["timeout_in_minutes"] == 80
    assert step["artifact_paths"] == ["artifacts/rocm-qwen3-tts-customvoice-merge/**/*"]
    assert "retry" not in step
    assert "timeout --signal=TERM --kill-after=2m 75m" in command
    assert "timeout --signal=TERM --kill-after=2m 80m" not in command
    assert _marker_expressions(step) == ["advanced_model"]
    assert command.count('--run-level "advanced_model"') == 1
    assert "--junitxml=" in command
    assert "pytest-summary.txt" in command
    assert "Expected exactly one executed Qwen3-TTS CustomVoice MERGE test" in command
    assert quoted == _CUSTOMVOICE_MERGE_NODES
    for node in _CUSTOMVOICE_MERGE_NODES:
        assert command.count(node) == 1
        assert AMD_MERGE_PIPELINE.read_text(encoding="utf-8").count(node) == 1
    assert _CUSTOMVOICE_QUARANTINE_LABEL not in labels
    assert "test_chunked_prefill_tail" not in command
    assert "send_audio_speech_request(request_config, request_num=get_max_batch_size())" in function
    assert "pytest.skip" not in function
    assert 'run_level in {"advanced_model", "full_model"}' in speech
    assert "_assert_transcript_matches" in speech


_WORKER_ONE_CARD_MARKER = "core_model and rocm and MI325 and cards_1"
_WORKER_ONE_CARD_FILES = (
    "tests/worker/test_batched_omni_output.py",
    "tests/worker/test_process_gpu_memory_cuda.py",
    "tests/worker/test_talker_cuda_graph.py",
    "tests/worker/test_eager_frame_kernels.py",
)
_WORKER_ONE_CARD_EXCLUDED = (
    "tests/worker/test_capture_query_bound_gpu.py",
    "tests/worker/test_decode_query_bound_gpu.py",
)
_WORKER_ONE_CARD_NODES = (
    "tests/worker/test_batched_omni_output.py::test_mixed_stop_flags_do_not_synchronize_cuda",
    "tests/worker/test_process_gpu_memory_cuda.py::test_returns_memory_for_current_process",
    "tests/worker/test_talker_cuda_graph.py::test_real_cuda_fused_first_capture_and_replay_match_eager_frames[False]",
    "tests/worker/test_talker_cuda_graph.py::test_real_cuda_fused_first_capture_and_replay_match_eager_frames[True]",
    "tests/worker/test_talker_cuda_graph.py::test_narrow_metadata_group_refresh_and_cache_reuse_cuda",
    "tests/worker/test_eager_frame_kernels.py::test_settled_decode_reuses_startup_kernel",
    "tests/worker/test_eager_frame_kernels.py::test_settled_frames_match_torch[step_dtype0]",
    "tests/worker/test_eager_frame_kernels.py::test_settled_frames_match_torch[step_dtype1]",
    "tests/worker/test_eager_frame_kernels.py::test_codec_graph_inputs_match_the_copies[3-8-1]",
    "tests/worker/test_eager_frame_kernels.py::test_codec_graph_inputs_match_the_copies[8-8-1]",
    "tests/worker/test_eager_frame_kernels.py::test_codec_graph_inputs_match_the_copies[2-4-25]",
    "tests/worker/test_eager_frame_kernels.py::test_eager_post_fills_codec_graph_inputs_and_scratch[3-8]",
    "tests/worker/test_eager_frame_kernels.py::test_eager_post_fills_codec_graph_inputs_and_scratch[8-8]",
    "tests/worker/test_eager_frame_kernels.py::test_history_scatter_preserves_independent_storage_and_offsets",
    "tests/worker/test_eager_frame_kernels.py::test_codec_direct_inputs_wait_for_slow_side_stream",
    "tests/worker/test_eager_frame_kernels.py::test_batched_history_recording_preserves_ragged_reordered_requests",
    "tests/worker/test_eager_frame_kernels.py::test_eager_mtp_kernels_compile_once_for_every_batch_size",
)


def test_worker_one_card_ready_stays_outside_r2_01() -> None:
    """READY blocks on the collected one-card worker nodes.

    The V2/shared cases retain their exact IDs after V1 removal and run in
    the dedicated worker job.
    """
    step = _find_step("ROCm · One-Card Worker GPU Test", AMD_READY_PIPELINE)
    command = "\n".join(step["commands"])
    body = command.split("nodes=(", 1)[1].split(")", 1)[0]
    quoted = tuple(re.findall(r'"(tests/[^"]+)"', body))

    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert step["timeout_in_minutes"] == 30
    assert step["artifact_paths"] == ["artifacts/rocm-worker-one-card/**/*"]
    assert "timeout --signal=TERM --kill-after=1m 25m" in command
    assert "timeout 30m" not in command
    assert _marker_expressions(step) == [
        _WORKER_ONE_CARD_MARKER,
        _WORKER_ONE_CARD_MARKER,
    ]
    assert command.count('--run-level "core_model"') == 2
    assert quoted == _WORKER_ONE_CARD_NODES
    assert len(_WORKER_ONE_CARD_NODES) == 17
    for path in _WORKER_ONE_CARD_FILES:
        assert sum(node.startswith(path + "::") for node in quoted) >= 1
        assert command.count(f"\n  {path} \\\n") == 2
    for path in _WORKER_ONE_CARD_EXCLUDED:
        assert path not in command
        assert "MI325" not in Path(path).read_text(encoding="utf-8")
    assert "diff -u /tmp/worker-ready-expected.txt" in command
    assert "--junitxml=" in command
    assert "Expected exactly 17 executed one-card worker GPU tests" in command
    assert "pytest.log" not in command
    assert "pytest-summary.txt" not in command
    assert "PIPESTATUS" not in command
    assert "tee " not in command

    for path in _WORKER_ONE_CARD_FILES[:1]:
        source = Path(path).read_text(encoding="utf-8")
        assert source.count('res={"cuda": "L4", "rocm": "MI325"}, num_cards=1') == 1
    # The Intel single-card lane selects some cases of this file too, so their
    # res dicts name a third platform. The AMD node list is unchanged: the marker
    # expression for this step is still core_model and rocm and MI325 and cards_1.
    talker = Path("tests/worker/test_talker_cuda_graph.py").read_text(encoding="utf-8")
    assert talker.count('res={"cuda": "L4", "rocm": "MI325"}, num_cards=1') == 2
    eager = Path("tests/worker/test_eager_frame_kernels.py").read_text(encoding="utf-8")
    assert eager.count('res={"cuda": "L4", "rocm": "MI325", "xpu": "B60"}, num_cards=1') == 3
    assert eager.count('res={"cuda": "L4", "rocm": "MI325"}, num_cards=1') == 5

    r2_01 = _find_step(
        "ROCm · Model Executor GPU Coverage (R2-01) · Shard %N/%t",
        AMD_READY_PIPELINE,
    )
    r2_01_command = "\n".join(r2_01["commands"])
    assert f"assert-pytest-collection.sh {R2_01_EXPECTED_COUNT}" in r2_01_command
    assert "tests/model_executor/" in r2_01_command
    for path in _WORKER_ONE_CARD_FILES:
        assert path not in r2_01_command


_DEVICE_REDUCTION_READY_MARKER = "core_model and diffusion and rocm and MI325 and cards_1"
_DEVICE_REDUCTION_READY_NODES = (
    "tests/diffusion/test_device_reduction.py::test_device_reduction_matches_a_float32_reference[dtype0]",
    "tests/diffusion/test_device_reduction.py::test_device_reduction_matches_a_float32_reference[dtype1]",
    "tests/diffusion/test_device_reduction.py::test_device_reduction_matches_a_float32_reference[dtype2]",
    "tests/diffusion/test_device_reduction.py::"
    "test_device_reduction_deviates_from_a_narrow_postprocess_by_at_most_one[dtype0]",
    "tests/diffusion/test_device_reduction.py::"
    "test_device_reduction_deviates_from_a_narrow_postprocess_by_at_most_one[dtype1]",
    "tests/diffusion/test_device_reduction.py::test_device_reduction_shrinks_hop1_payload_4x",
    "tests/diffusion/test_device_reduction.py::test_device_reduction_stays_on_device",
    "tests/diffusion/test_device_reduction.py::test_device_reduction_without_denormalize_matches_already_unit_range",
    "tests/diffusion/test_diffusion_engine.py::test_move_tensor_tree_moves_nested_cuda_tensors_to_cpu",
    "tests/diffusion/test_wan_device_reduction.py::"
    "test_wan_media_reduction_matches_float32_reference_and_bounds_native_path",
    "tests/diffusion/test_wan_device_reduction.py::test_wan_uint8_media_finalization_does_not_rescale",
    "tests/diffusion/test_wan_device_reduction.py::test_diffusion_output_to_cpu_moves_wan_media_off_device",
    "tests/diffusion/test_wan_device_reduction.py::test_small_typed_media_is_on_cpu_before_ipc",
    "tests/diffusion/test_wan_device_reduction.py::test_wan_float_media_finalization_matches_the_legacy_path",
    "tests/diffusion/test_wan_device_reduction.py::test_oom_fallback_media_packs_without_device_widening",
    "tests/diffusion/test_wan_device_reduction.py::test_oom_fallback_recovers_the_allocator",
    "tests/diffusion/test_wan_device_reduction.py::test_oom_fallback_releases_late_uint8_traceback_before_clone",
)


def test_device_reduction_ready_pins_collected_gpu_nodes() -> None:
    """READY blocks on the one-card device-reduction GPU nodes.

    Local collection returned the dtype ids for test_device_reduction.py and
    the engine case. test_wan_device_reduction.py did not import
    (vllm.renderers.chat_utils). Its nodes are the unparametrized GPU
    functions. The non-5D CPU case stays off this marker.
    """
    step = _find_step("ROCm · Diffusion Device-Reduction GPU Test", AMD_READY_PIPELINE)
    command = "\n".join(step["commands"])
    body = command.split("nodes=(", 1)[1].split(")", 1)[0]
    quoted = tuple(re.findall(r'"(tests/[^"]+)"', body))
    reduction = Path("tests/diffusion/test_device_reduction.py").read_text(encoding="utf-8")
    wan = Path("tests/diffusion/test_wan_device_reduction.py").read_text(encoding="utf-8")
    engine = Path("tests/diffusion/test_diffusion_engine.py").read_text(encoding="utf-8")

    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert step["timeout_in_minutes"] == 20
    assert step["artifact_paths"] == ["artifacts/rocm-device-reduction/**/*"]
    assert "timeout --signal=TERM --kill-after=1m 15m" in command
    assert _marker_expressions(step) == [
        _DEVICE_REDUCTION_READY_MARKER,
        _DEVICE_REDUCTION_READY_MARKER,
    ]
    assert command.count('--run-level "core_model"') == 2
    assert quoted == _DEVICE_REDUCTION_READY_NODES
    assert len(quoted) == 17
    assert "test_device_reduction_rejects_non_5d" not in command
    assert "test_mossimage_ops.py" not in command
    assert "test_diffusion_worker.py" not in command
    assert "test_wan22" not in command
    assert "diff -u /tmp/device-reduction-ready-expected.txt" in command
    assert "--junitxml=" in command
    assert "Expected exactly 17 executed device-reduction GPU tests" in command
    assert "pytest.log" not in command
    assert "pytest-summary.txt" not in command
    assert "PIPESTATUS" not in command
    assert "tee " not in command
    assert reduction.count("@_also_rocm_mi325") == 5
    assert 'res={"cuda": "L4", "rocm": "MI325"}, num_cards=1' in wan
    assert engine.count('res={"cuda": "L4", "rocm": "MI325"}, num_cards=1') == 1


_WORKER_COPY_MARKER = "core_model and rocm and MI325 and cards_1"
_WORKER_COPY_FILES = (
    "tests/worker/test_device_copy.py",
    "tests/worker/test_intermediate_buffer_cuda_residency.py",
    "tests/worker/test_omni_ar_model_runner_cuda.py",
)
_WORKER_COPY_OWNED_BY_9552 = _WORKER_ONE_CARD_FILES
_WORKER_COPY_EXCLUDED = (
    "tests/worker/test_index_staging.py",
    "tests/worker/test_shared_stage_cuda.py",
    "tests/worker/test_staged_writes.py",
    "tests/worker/test_capture_query_bound_gpu.py",
    "tests/worker/test_decode_query_bound_gpu.py",
)
_WORKER_COPY_NODES = (
    "tests/worker/test_device_copy.py::test_tensor_copy_cuda_handles_pageable_and_pinned_sources",
    "tests/worker/test_device_copy.py::test_device_stager_views_survive_until_their_readers_finish",
    "tests/worker/test_device_copy.py::test_device_stager_empty_input_does_not_consume_a_ring_slot",
    "tests/worker/test_intermediate_buffer_cuda_residency.py::"
    "test_gpu_resident_values_stay_on_device_after_update[key0-dtype0]",
    "tests/worker/test_intermediate_buffer_cuda_residency.py::"
    "test_gpu_resident_values_stay_on_device_after_update[key1-dtype1]",
    "tests/worker/test_omni_ar_model_runner_cuda.py::test_chunked_fixed_token_scores_are_copied_from_cuda",
)


def test_worker_copy_ready_pins_remaining_one_card_nodes() -> None:
    """READY blocks on the remaining one-card copy cases.

    The marker selects both intermediate-buffer residency rows and the three
    device-copy GPU tests. #9552's worker files stay on the other job.
    """
    step = _find_step("ROCm · One-Card Worker Copy Test", AMD_READY_PIPELINE)
    command = "\n".join(step["commands"])
    body = command.split("nodes=(", 1)[1].split(")", 1)[0]
    quoted = tuple(re.findall(r'"(tests/[^"]+)"', body))

    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert step["timeout_in_minutes"] == 25
    assert step["artifact_paths"] == ["artifacts/rocm-worker-copy/**/*"]
    assert "timeout --signal=TERM --kill-after=1m 20m" in command
    assert "timeout 25m" not in command
    assert _marker_expressions(step) == [_WORKER_COPY_MARKER, _WORKER_COPY_MARKER]
    assert command.count('--run-level "core_model"') == 2
    assert quoted == _WORKER_COPY_NODES
    assert len(_WORKER_COPY_NODES) == 6
    assert set(quoted).isdisjoint(_WORKER_ONE_CARD_NODES)
    residency = [node for node in quoted if "test_intermediate_buffer_cuda_residency.py::" in node]
    assert residency == [
        "tests/worker/test_intermediate_buffer_cuda_residency.py::"
        "test_gpu_resident_values_stay_on_device_after_update[key0-dtype0]",
        "tests/worker/test_intermediate_buffer_cuda_residency.py::"
        "test_gpu_resident_values_stay_on_device_after_update[key1-dtype1]",
    ]
    for path in _WORKER_COPY_FILES:
        assert sum(node.startswith(path + "::") for node in quoted) >= 1
        assert command.count(f"\n  {path} \\\n") == 2
    for path in _WORKER_COPY_OWNED_BY_9552:
        assert path not in command
    for path in _WORKER_COPY_EXCLUDED:
        assert path not in command
    assert "test_tensor_copy_cpu_preserves_view_and_dtype" not in command
    assert "test_device_stager_cpu_falls_back_to_a_copy" not in command
    assert "diff -u /tmp/worker-copy-ready-expected.txt" in command
    assert "--junitxml=" in command
    assert "Expected exactly 6 executed one-card worker copy tests" in command

    # As above: the Intel lane also runs this file, so the dicts name xpu as well.
    device_copy = Path(_WORKER_COPY_FILES[0]).read_text(encoding="utf-8")
    assert device_copy.count('res={"cuda": "L4", "rocm": "MI325", "xpu": "B60"}, num_cards=1') == 1
    assert device_copy.count('res={"cuda": "L4", "rocm": "MI325"}, num_cards=1') == 2
    assert device_copy.count("@pytest.mark.cpu") == 2
    residency_source = Path(_WORKER_COPY_FILES[1]).read_text(encoding="utf-8")
    assert residency_source.count('res={"cuda": "L4", "rocm": "MI325"}, num_cards=1') == 1
    runner = Path(_WORKER_COPY_FILES[2]).read_text(encoding="utf-8")
    assert runner.count('res={"cuda": "L4", "rocm": "MI325"}, num_cards=1') == 1

    r2_01 = _find_step(
        "ROCm · Model Executor GPU Coverage (R2-01) · Shard %N/%t",
        AMD_READY_PIPELINE,
    )
    r2_01_command = "\n".join(r2_01["commands"])
    assert f"assert-pytest-collection.sh {R2_01_EXPECTED_COUNT}" in r2_01_command
    for path in _WORKER_COPY_FILES:
        assert path not in r2_01_command


_PAUSE_KEEP_READY_MARKER = "core_model and diffusion and rocm and MI325 and cards_2"
_PAUSE_KEEP_READY_NODE = (
    "tests/diffusion/distributed/test_pause_keep_two_ranks.py::test_keep_pause_two_ranks_ack_and_rank_failure"
)


def test_pause_keep_two_ranks_ready_pins_the_mi325_node() -> None:
    """READY fail-closes on the two-rank pause-keep case."""
    step = _find_step("ROCm · Pause-Keep Two-Rank GPU Test", AMD_READY_PIPELINE)
    command = "\n".join(step["commands"])
    source = Path("tests/diffusion/distributed/test_pause_keep_two_ranks.py").read_text(encoding="utf-8")

    assert step["agent_pool"] == "mi300_2"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "NonBlocking"
    assert step["timeout_in_minutes"] == 40
    assert "timeout --signal=TERM --kill-after=1m 30m" in command
    assert "export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=1200" in command
    assert "VLLM_ROCM_USE_AITER=0" not in command
    _assert_build_scoped_aiter_mha_cache(step, "test_pause_keep_two_ranks.py", publishes=False)
    assert _marker_expressions(step) == [
        _PAUSE_KEEP_READY_MARKER,
        _PAUSE_KEEP_READY_MARKER,
    ]
    assert command.count('--run-level "core_model"') == 2
    assert command.count(_PAUSE_KEEP_READY_NODE) == 1
    assert "diff -u /tmp/pause-keep-ready-expected.txt" in command
    assert "cards_3" not in command
    assert "cards_4" not in command
    assert "test_diffusion_worker.py" not in command
    assert 'res={"cuda": "L4", "rocm": "MI325"}, num_cards=2' in source


_VERL_GENERATE_READY_MARKER = "core_model and diffusion and rocm and MI325 and cards_1"
_VERL_GENERATE_READY_NODE = "tests/e2e/features/rlhf_test/test_verl_omni_e2e.py::test_generate"
_VERL_GENERATE_JUNIT_MESSAGE = "Expected exactly one executed VeRL-Omni generate test"


def test_verl_generate_ready_pins_the_mi325_node() -> None:
    """READY blocks on the one-card VeRL-Omni generate case."""
    step = _find_step("ROCm · VeRL-Omni Generate GPU Test", AMD_READY_PIPELINE)
    command = "\n".join(step["commands"])
    source = Path("tests/e2e/features/rlhf_test/test_verl_omni_e2e.py").read_text(encoding="utf-8")
    server = Path("tests/e2e/features/helpers/verl_omni_server.py").read_text(encoding="utf-8")

    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert step["timeout_in_minutes"] == 40
    assert step["artifact_paths"] == ["artifacts/rocm-verl-generate/**/*"]
    assert "timeout --signal=TERM --kill-after=1m 30m" in command
    assert _marker_expressions(step) == [
        _VERL_GENERATE_READY_MARKER,
        _VERL_GENERATE_READY_MARKER,
    ]
    assert command.count('--run-level "core_model"') == 2
    assert command.count(_VERL_GENERATE_READY_NODE) == 1
    assert "diff -u /tmp/verl-generate-ready-expected.txt" in command
    assert "--junitxml=" in command
    assert _VERL_GENERATE_JUNIT_MESSAGE in command
    assert "pytest.log" not in command
    assert "pytest-summary.txt" not in command
    assert "PIPESTATUS" not in command
    assert "tee " not in command
    assert "export DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA" in command
    assert "VLLM_OMNI_DLO_DP_WAVE_TIMEOUT" not in command
    assert "test_weight_transfer" not in command
    assert "ray==" not in command
    assert "omegaconf==" not in command
    assert 'res={"cuda": "L4", "rocm": "MI325"}, num_cards=1' in source
    assert 'tempfile.mkdtemp(prefix="ray-", dir="/tmp")' in source
    assert "_temp_dir=ray_temp_dir" in source
    assert "ray.get(refs, timeout=600)" in source
    assert "server.shutdown.remote()" in source
    assert source.index("server.shutdown.remote()") < source.index("ray.shutdown()")
    shutdown = server.split("async def shutdown", 1)[1].split("async def generate", 1)[0]
    assert "workers = _snapshot_diffusion_workers()" in shutdown
    assert shutdown.index("workers = _snapshot_diffusion_workers()") < shutdown.index("self.engine.shutdown()")
    assert "children(recursive=True)" in server
    assert "psutil.wait_procs" in shutdown
    assert "multiprocessing.active_children" not in server


_TINY_DIFFUSION_BASE_MARKER = "core_model and diffusion and rocm and MI325 and cards_1"
_TINY_DIFFUSION_BASE_NODES = (
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[AnimaPipeline]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[Flux2KleinPipeline]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[Flux2Pipeline[cache_dit+layerwise_offload]]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[Flux2Pipeline]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[FluxKontextPipeline]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[FluxPipeline]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[Krea2Pipeline]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[LTX2Pipeline]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[LTX2TextToAudioPipeline]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[LongCatImageEditPipeline[tea_cache]]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[LongCatImageEditPipeline]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[LongCatImagePipeline[tea_cache]]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[LongCatImagePipeline]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[QwenImageEditPipeline]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[QwenImageEditPlusPipeline]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[QwenImagePipeline]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[SanaImageToVideoPipeline]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[SanaVideoPipeline[cache_dit+cpu_offload]]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[SanaVideoPipeline[cache_dit+layerwise_offload]]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[SanaVideoPipeline[cache_dit]]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[SanaVideoPipeline[cpu_offload]]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[SanaVideoPipeline[layerwise_offload]]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[SanaVideoPipeline]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[StableDiffusion3Pipeline[cache_dit+layerwise_offload]]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[StableDiffusion3Pipeline]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[StableDiffusionXLPipeline[cpu_offload]]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[StableDiffusionXLPipeline]",
    "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[WanPipeline]",
    "tests/model_tests/diffusion/test_common_online.py::test_online_on_supported_tasks[AnimaPipeline]",
    "tests/model_tests/diffusion/test_common_online.py::test_online_on_supported_tasks[Flux2KleinPipeline]",
    "tests/model_tests/diffusion/test_common_online.py::test_online_on_supported_tasks[Flux2Pipeline]",
    "tests/model_tests/diffusion/test_common_online.py::test_online_on_supported_tasks[FluxKontextPipeline]",
    "tests/model_tests/diffusion/test_common_online.py::test_online_on_supported_tasks[FluxPipeline]",
    "tests/model_tests/diffusion/test_common_online.py::test_online_on_supported_tasks[Krea2Pipeline]",
    "tests/model_tests/diffusion/test_common_online.py::test_online_on_supported_tasks[LTX2Pipeline]",
    "tests/model_tests/diffusion/test_common_online.py::test_online_on_supported_tasks[LTX2TextToAudioPipeline]",
    "tests/model_tests/diffusion/test_common_online.py::test_online_on_supported_tasks[LongCatImageEditPipeline]",
    "tests/model_tests/diffusion/test_common_online.py::test_online_on_supported_tasks[LongCatImagePipeline]",
    "tests/model_tests/diffusion/test_common_online.py::test_online_on_supported_tasks[QwenImageEditPipeline]",
    "tests/model_tests/diffusion/test_common_online.py::test_online_on_supported_tasks[QwenImageEditPlusPipeline]",
    "tests/model_tests/diffusion/test_common_online.py::test_online_on_supported_tasks[QwenImagePipeline]",
    "tests/model_tests/diffusion/test_common_online.py::test_online_on_supported_tasks[SanaImageToVideoPipeline]",
    "tests/model_tests/diffusion/test_common_online.py::test_online_on_supported_tasks[SanaVideoPipeline]",
    "tests/model_tests/diffusion/test_common_online.py::test_online_on_supported_tasks[StableDiffusion3Pipeline]",
    "tests/model_tests/diffusion/test_common_online.py::test_online_on_supported_tasks[StableDiffusionXLPipeline]",
    "tests/model_tests/diffusion/test_common_online.py::test_online_on_supported_tasks[WanPipeline]",
)


def test_tiny_diffusion_base_ready_pins_one_card_nodes() -> None:
    """READY fail-closes on the one-card tiny-diffusion node ids.

    The ids are the pytest.param ids from the single-device branch. Local
    collection did not import the real modules (vllm RequestError / vllm._C).
    Mirrors every case the CUDA READY job runs. One-card acceleration groups
    on that branch are included; multi-GPU full_model groups are not.
    """
    step = _find_step("ROCm · Tiny Diffusion Base GPU Test", AMD_READY_PIPELINE)
    command = "\n".join(step["commands"])
    body = command.split("nodes=(", 1)[1].split(")", 1)[0]
    quoted = tuple(re.findall(r'"(tests/[^"]+)"', body))

    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["grade"] == "Blocking"
    assert step["env"]["DIFFUSION_ATTENTION_BACKEND"] == "TORCH_SDPA"
    assert step["timeout_in_minutes"] == 60
    assert step["artifact_paths"] == ["artifacts/rocm-tiny-diffusion-base/**/*"]
    assert "timeout --signal=TERM --kill-after=1m 50m" in command
    assert "timeout 60m" not in command
    assert _marker_expressions(step) == [
        _TINY_DIFFUSION_BASE_MARKER,
        _TINY_DIFFUSION_BASE_MARKER,
    ]
    assert command.count('--run-level "core_model"') == 2
    assert command.count('"$${nodes[@]}"') == 3
    assert "pytest -n" not in command
    assert "-n 4" not in command
    assert "VLLM_ROCM_USE_AITER=0" not in command
    assert "full_model" not in "\n".join(_marker_expressions(step))
    assert "tests/distributed" not in command
    assert quoted == _TINY_DIFFUSION_BASE_NODES
    assert len(quoted) == 46
    offline = [node for node in quoted if "test_common_offline.py::" in node]
    online = [node for node in quoted if "test_common_online.py::" in node]
    assert len(offline) == 28
    assert len(online) == 18
    assert "diff -u /tmp/tiny-diffusion-base-ready-expected.txt" in command
    assert "--junitxml=" in command

    nightly = _find_step(
        "ROCm · Tiny Diffusion Multi-GPU · 2-GPU",
        AMD_NIGHTLY_PIPELINE,
    )
    assert all("cards_1" not in marker for marker in _marker_expressions(nightly))


# Online video determinism/multi-output subtests skip by design on every platform.
_TINY_DIFFUSION_BASE_KNOWN_SKIPS = (
    ("LTX2Pipeline", "Online determinism isn't supported for DiffusionTasks.TEXT_TO_VIDEO."),
    ("LTX2Pipeline", "Online determinism isn't supported for DiffusionTasks.IMAGE_TO_VIDEO."),
    ("LTX2Pipeline", "Online multi-output isn't supported for DiffusionTasks.TEXT_TO_VIDEO."),
    ("LTX2Pipeline", "Online multi-output isn't supported for DiffusionTasks.IMAGE_TO_VIDEO."),
    ("SanaImageToVideoPipeline", "Online determinism isn't supported for DiffusionTasks.IMAGE_TO_VIDEO."),
    ("SanaVideoPipeline", "Online determinism isn't supported for DiffusionTasks.TEXT_TO_VIDEO."),
    ("WanPipeline", "Online determinism isn't supported for DiffusionTasks.TEXT_TO_VIDEO."),
    ("WanPipeline", "Online multi-output isn't supported for DiffusionTasks.TEXT_TO_VIDEO."),
)


@pytest.mark.parametrize(
    "scenario",
    [
        "pass",
        "subtests",
        "missing",
        "duplicate",
        "wrong-node",
        "skipped",
        "failure",
        "error",
        "subtest-skip",
        "missing-known-skip",
        "offline-video-skip",
        "image-skip",
    ],
)
def test_tiny_diffusion_base_ready_checks_executed_nodes(tmp_path: Path, scenario: str) -> None:
    step = _find_step("ROCm · Tiny Diffusion Base GPU Test", AMD_READY_PIPELINE)
    command = "\n".join(step["commands"])
    guard = split(command[command.index("python -c ") :])[2]
    expected = tmp_path / "expected.txt"
    expected.write_text("\n".join(_TINY_DIFFUSION_BASE_NODES), encoding="utf-8")
    root = ET.Element("testsuites")
    # Pytest 9 counts successful subtests in this total without adding testcase nodes.
    suite = ET.SubElement(
        root, "testsuite", tests="186" if scenario == "subtests" else "54", skipped="8", failures="0", errors="0"
    )
    cases = {}
    for node in _TINY_DIFFUSION_BASE_NODES:
        module, name = node.split("::", 1)
        cases[node] = ET.SubElement(
            suite, "testcase", classname=module.removesuffix(".py").replace("/", "."), name=name
        )
    online = "tests/model_tests/diffusion/test_common_online.py::test_online_on_supported_tasks"
    known_skips = list(_TINY_DIFFUSION_BASE_KNOWN_SKIPS)
    if scenario == "missing-known-skip":
        known_skips.pop()
    for model, message in known_skips:
        ET.SubElement(cases[f"{online}[{model}]"], "skipped", type="pytest.skip", message=message)
    if scenario == "missing":
        suite.remove(suite[-1])
    elif scenario == "duplicate":
        suite[-1].attrib.update(suite[0].attrib)
    elif scenario == "wrong-node":
        suite[-1].set("name", "unexpected_test")
    elif scenario in {"skipped", "failure", "error"}:
        ET.SubElement(suite[-1], scenario)
    elif scenario == "subtest-skip":
        suite.set("skipped", "9")
    elif scenario == "offline-video-skip":
        skip = cases[f"{online}[WanPipeline]"].findall("skipped")[-1]
        cases[f"{online}[WanPipeline]"].remove(skip)
        offline = "tests/model_tests/diffusion/test_common_offline.py::test_pipeline_on_supported_tasks[WanPipeline]"
        cases[offline].append(skip)
    elif scenario == "image-skip":
        skip = cases[f"{online}[WanPipeline]"].findall("skipped")[-1]
        skip.set("message", "Online multi-output isn't supported for DiffusionTasks.TEXT_TO_IMAGE.")
    report = tmp_path / "pytest.xml"
    ET.ElementTree(root).write(report)
    result = subprocess.run(
        [sys.executable, "-c", guard, str(report), str(expected)], capture_output=True, text=True, check=False
    )
    assert result.returncode == (0 if scenario in {"pass", "subtests"} else 5), result.stdout + result.stderr


_DISTRIBUTED_BUFFER_READY_LABEL = "ROCm · Distributed Buffer GPU Smokes"
_DISTRIBUTED_BUFFER_READY_MARKER = "core_model and rocm and MI325 and cards_1"
_DISTRIBUTED_BUFFER_READY_FILE = "tests/distributed/omni_connectors/test_mooncake_transfer_engine_buffer.py"
_DISTRIBUTED_BUFFER_READY_NODES = (
    f"{_DISTRIBUTED_BUFFER_READY_FILE}::TestManagedBuffer::test_to_bytes_cuda_pool",
    f"{_DISTRIBUTED_BUFFER_READY_FILE}::TestMooncakePackedPayloadSmoke::test_from_bytes_device_cuda_round_trip",
)
_DISTRIBUTED_BUFFER_JUNIT_MESSAGE = "Expected exactly two executed distributed buffer GPU smokes"
_DEVICE_REDUCTION_JUNIT_MESSAGE = "Expected exactly 17 executed device-reduction GPU tests"


def _quoted_ready_nodes(command: str) -> tuple[str, ...]:
    body = command.split(")", 1)[0]
    return tuple(re.findall(r'"(tests/[^"]+)"', body))


def _minijinja_bin() -> str | None:
    found = shutil.which("minijinja-cli")
    if found:
        return found
    cargo = Path.home() / ".cargo" / "bin" / "minijinja-cli"
    if cargo.is_file():
        return str(cargo)
    return None


def _walk_rendered_steps(steps: list[dict]):
    for step in steps:
        if step.get("label"):
            yield step
        yield from _walk_rendered_steps(step.get("steps", []))


def _rendered_ready_step(label: str, pipeline: Path = AMD_READY_PIPELINE) -> dict:
    """Render ``pipeline`` (READY by default) and return the leaf whose label ends with ``label``."""
    minijinja = _minijinja_bin()
    if minijinja is None:
        pytest.skip("minijinja-cli is required to render the AMD pipeline")
    assert minijinja is not None
    result = subprocess.run(
        [
            minijinja,
            str(AMD_TEMPLATE),
            str(pipeline),
            "-D",
            "branch=feature",
            "-D",
            "list_file_diff=.buildkite/amd/test-amd-ready.yml",
            "-D",
            "run_all=0",
            "-D",
            "nightly=0",
            "-D",
            "mirror_hw=amdproduction",
            "-D",
            "fail_fast=true",
            "-D",
            "vllm_use_precompiled=1",
            "-D",
            "vllm_merge_base_commit=HEAD",
            "-D",
            "cov_enabled=0",
            "-D",
            "vllm_ci_branch=main",
            "-D",
            "vllm_aiter_mha_trusted_commit=test",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    rendered = yaml.safe_load(result.stdout)
    matches = [step for step in _walk_rendered_steps(rendered["steps"]) if step["label"].endswith(label)]
    assert len(matches) == 1, [step["label"] for step in matches]
    return matches[0]


def test_verl_generate_ready_renders_blocking() -> None:
    """The VeRL generate job renders as a hard failure on amd_mi300_1."""
    label = "ROCm · VeRL-Omni Generate GPU Test"
    step = _find_step(label, AMD_READY_PIPELINE)
    command = "\n".join(step["commands"])
    assert step["grade"] == "Blocking"
    assert step["agent_pool"] == "mi300_1"
    assert command.count(_VERL_GENERATE_READY_NODE) == 1
    assert "export DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA" in command
    rendered = _rendered_ready_step(label)
    assert rendered["agents"]["queue"] == "amd_mi300_1"
    assert rendered["depends_on"] == "amd-build"
    assert rendered["soft_fail"] is False
    assert rendered["env"]["VLLM_ROCM_USE_AITER"] == "0"


def test_qwen3_omni_async_perf_renders_after_the_no_async_perf() -> None:
    """The async perf job waits for the no-async job and still runs when it fails."""
    no_async = _rendered_ready_step("Qwen3-Omni No-Async-Chunk Perf", AMD_NIGHTLY_PIPELINE)
    async_chunk = _rendered_ready_step("Qwen3-Omni Async-Chunk Perf", AMD_NIGHTLY_PIPELINE)
    assert no_async["depends_on"] == "amd-build"
    assert "allow_dependency_failure" not in no_async
    assert async_chunk["depends_on"] == no_async["key"]
    assert async_chunk["allow_dependency_failure"] is True
    assert no_async["soft_fail"] is async_chunk["soft_fail"] is True


@pytest.mark.parametrize(
    ("label", "size"),
    [
        ("Diffusion X2I · Perf · Qwen-Image-2.1-Turbo · 1-GPU", "16Gi"),
        ("Diffusion X2V · Perf · LingBot World realtime · 2-GPU", "32Gi"),
        ("Diffusion X2I · Perf · HunyuanImage3 Distil FP8 AR TP2 + DiT SP2 · 4-GPU", "64Gi"),
    ],
)
def test_pod_dev_shm_scales_with_gpu_count(label: str, size: str) -> None:
    """Multi-GPU stages pass KV caches through /dev/shm; 16 GiB per GPU (16.6 GB peak seen on 4 GPUs)."""
    rendered = _rendered_ready_step(label, AMD_NIGHTLY_PIPELINE)
    pod = rendered["plugins"][0]["kubernetes"]["podSpecPatch"]
    devshm = next(volume for volume in pod["volumes"] if volume["name"] == "devshm")
    assert devshm["emptyDir"] == {"medium": "Memory", "sizeLimit": size}


def test_distributed_buffer_ready_pins_two_gpu_smokes() -> None:
    """READY fail-closes on the two device-buffer round trips.

    The module cpu mark stays on the CPU cases so those tests remain in the
    CPU collection. hardware_test supplies rocm, MI325, and cards_1.
    """
    step = _find_step(_DISTRIBUTED_BUFFER_READY_LABEL, AMD_READY_PIPELINE)
    command = "\n".join(step["commands"])
    body = command.split("nodes=(", 1)[1].split(")", 1)[0]
    quoted = tuple(re.findall(r'"(tests/[^"]+)"', body))
    source = Path(_DISTRIBUTED_BUFFER_READY_FILE).read_text(encoding="utf-8")

    assert step["agent_pool"] == "mi300_1"
    assert step["mirror_hardwares"] == ["amdproduction"]
    assert step["depends_on"] == "amd-build"
    assert step["grade"] == "Blocking"
    assert step["timeout_in_minutes"] == 30
    assert step["artifact_paths"] == ["artifacts/rocm-distributed-buffer/**/*"]
    assert "timeout --signal=TERM --kill-after=1m 20m" in command
    assert "timeout 30m" not in command
    assert _marker_expressions(step) == [
        _DISTRIBUTED_BUFFER_READY_MARKER,
        _DISTRIBUTED_BUFFER_READY_MARKER,
    ]
    assert command.count('--run-level "core_model"') == 2
    assert quoted == _DISTRIBUTED_BUFFER_READY_NODES
    assert command.count(_DISTRIBUTED_BUFFER_READY_NODES[0]) == 2
    assert command.count(_DISTRIBUTED_BUFFER_READY_NODES[1]) == 2
    assert "diff -u /tmp/distributed-buffer-ready-expected.txt" in command
    assert "--junitxml=" in command
    assert _DISTRIBUTED_BUFFER_JUNIT_MESSAGE in command
    assert "pytest.log" not in command
    assert "pytest-summary.txt" not in command
    assert "PIPESTATUS" not in command
    assert "tee " not in command
    assert "VLLM_ROCM_USE_AITER=1" not in command
    assert "pytestmark = [pytest.mark.parallel, pytest.mark.core_model]" in source
    assert source.count("@pytest.mark.cpu") == 6
    assert source.count('res={"cuda": "L4", "rocm": "MI325"}, num_cards=1') == 2
    template = AMD_TEMPLATE.read_text(encoding="utf-8")
    assert template.count('{% if step.grade and step.grade == "Blocking" %}') == 2
    assert template.count("soft_fail: false") >= 2


def test_distributed_buffer_ready_renders_blocking() -> None:
    """The Blocking grade renders onto amd_mi300_1 with soft_fail false."""
    rendered = _rendered_ready_step(_DISTRIBUTED_BUFFER_READY_LABEL)
    assert rendered["agents"]["queue"] == "amd_mi300_1"
    assert rendered["depends_on"] == "amd-build"
    assert rendered["soft_fail"] is False
    assert rendered["env"]["VLLM_ROCM_USE_AITER"] == "0"


def test_device_reduction_ready_renders_blocking() -> None:
    """The device-reduction job renders as a hard failure on amd_mi300_1."""
    label = "ROCm · Diffusion Device-Reduction GPU Test"
    step = _find_step(label, AMD_READY_PIPELINE)
    assert step["grade"] == "Blocking"
    assert step["agent_pool"] == "mi300_1"
    assert len(_DEVICE_REDUCTION_READY_NODES) == 17
    rendered = _rendered_ready_step(label)
    assert rendered["agents"]["queue"] == "amd_mi300_1"
    assert rendered["depends_on"] == "amd-build"
    assert rendered["soft_fail"] is False
    assert rendered["env"]["VLLM_ROCM_USE_AITER"] == "0"


@pytest.mark.parametrize(
    ("label", "expected_message"),
    [
        (
            "ROCm · One-Card Worker GPU Test",
            "Expected exactly 17 executed one-card worker GPU tests",
        ),
        (
            "ROCm · One-Card Worker Copy Test",
            "Expected exactly 6 executed one-card worker copy tests",
        ),
    ],
    ids=("worker", "copy"),
)
def test_worker_ready_jobs_render_blocking(label: str, expected_message: str) -> None:
    """Both one-card worker jobs render as hard failures on amd_mi300_1."""
    step = _find_step(label, AMD_READY_PIPELINE)
    assert step["grade"] == "Blocking"
    assert step["agent_pool"] == "mi300_1"
    assert expected_message in "\n".join(step["commands"])
    rendered = _rendered_ready_step(label)
    assert rendered["agents"]["queue"] == "amd_mi300_1"
    assert rendered["depends_on"] == "amd-build"
    assert rendered["soft_fail"] is False
    assert rendered["env"]["VLLM_ROCM_USE_AITER"] == "0"


def test_minicpmo_ready_grades_render_blocking() -> None:
    """The three MiniCPM READY grades are Blocking and the JUnit guards remain."""
    for label, _timeout, _command_timeout, _artifact, _nodes, junit_message in _MINICPMO_READY_JOBS:
        step = _find_step(label, AMD_READY_PIPELINE)
        command = "\n".join(step["commands"])
        assert step["grade"] == "Blocking"
        assert step["agent_pool"] == "mi300_1"
        assert junit_message in command
        assert "--junitxml=" in command
        rendered = _rendered_ready_step(label)
        assert rendered["agents"]["queue"] == "amd_mi300_1"
        assert rendered["depends_on"] == "amd-build"
        assert rendered["soft_fail"] is False
        assert rendered["env"]["VLLM_ROCM_USE_AITER"] == "0"


def test_weekly_final_diffusion_parity_qualifiers_are_blocking() -> None:
    weekly = _load_yaml(AMD_WEEKLY_PIPELINE)
    steps = [step for group in weekly["steps"] for step in group["steps"]]

    promoted_labels = _FINAL_DIFFUSION_PARITY_WEEKLY_LABELS | {
        "SenseNova-U1 functional and accuracy · 1-GPU",
        "Bagel online · 2-GPU",
        "Bagel multi-replica · 4-GPU",
    }
    assert len(steps) == 78
    assert len(promoted_labels) == 13
    assert {step["label"] for step in steps if step["label"] in promoted_labels} == promoted_labels
    assert all(step["grade"] == "Blocking" for step in steps)


@dataclass(frozen=True)
class _JunitGuardJob:
    expected_tests: int
    step_label: str
    expected_message: str
    artifact_env: str
    job_id_prefix: str
    pipeline_path: Path = AMD_NIGHTLY_PIPELINE
    command_fragment: str = "pytest -s -v -ra"
    extra_env: dict[str, str] | None = None


# Keep each job and each exit condition as an independent pytest item.
@pytest.mark.parametrize(
    "job",
    [
        _JunitGuardJob(
            expected_tests=5,
            step_label=_R2_02_LABEL,
            expected_message=_R2_02_JUNIT_MESSAGE,
            artifact_env="R2_02_ARTIFACT_DIR",
            job_id_prefix="r2-02-guard",
            pipeline_path=AMD_READY_PIPELINE,
        ),
        _JunitGuardJob(
            expected_tests=8,
            step_label="Qwen2.5-Omni expansion · 2-GPU",
            expected_message="Expected exactly eight executed Qwen2.5-Omni weekly tests",
            artifact_env="ROCM_QWEN25_WEEKLY_ARTIFACT_DIR",
            job_id_prefix="qwen25-omni-weekly-guard",
            pipeline_path=AMD_WEEKLY_PIPELINE,
        ),
        _JunitGuardJob(
            expected_tests=2,
            step_label="Covo-Audio · 1-GPU",
            expected_message="Expected exactly two executed Covo-Audio tests",
            artifact_env="ROCM_COVO_WEEKLY_ARTIFACT_DIR",
            job_id_prefix="covo-audio-weekly-guard",
            pipeline_path=AMD_WEEKLY_PIPELINE,
        ),
        _JunitGuardJob(
            expected_tests=3,
            step_label="Bagel offline shared · 1-GPU",
            expected_message="Expected exactly three executed shared offline Bagel tests",
            artifact_env="ROCM_BAGEL_OFFLINE_WEEKLY_ARTIFACT_DIR",
            job_id_prefix="bagel-offline-weekly-guard",
            pipeline_path=AMD_WEEKLY_PIPELINE,
            command_fragment='pytest -s -v -ra "$${nodes[@]}"',
        ),
        _JunitGuardJob(
            expected_tests=3,
            step_label="Moss TTS expansion · 1-GPU",
            expected_message="Expected exactly three executed Moss TTS weekly tests",
            artifact_env="ROCM_MOSS_WEEKLY_ARTIFACT_DIR",
            job_id_prefix="moss-tts-weekly-guard",
            pipeline_path=AMD_WEEKLY_PIPELINE,
        ),
        _JunitGuardJob(
            expected_tests=1,
            step_label="Stable Audio Layerwise Offload",
            expected_message="Expected exactly one executed Stable Audio layerwise-offload test",
            artifact_env="LAYERWISE_OFFLOAD_ARTIFACT_DIR",
            job_id_prefix="layerwise-offload-guard",
        ),
        _JunitGuardJob(
            expected_tests=1,
            step_label="Qwen-Image Diffusers Backend Similarity",
            expected_message="Expected exactly one executed Qwen-Image backend similarity test",
            artifact_env="ROCM_QWEN_IMAGE_BACKEND_ARTIFACT_DIR",
            job_id_prefix="qwen-image-guard",
        ),
        _JunitGuardJob(
            expected_tests=6,
            step_label="MiniCPM-o 4.5 Duplex Function",
            expected_message="Expected exactly six executed MiniCPM-o duplex tests",
            artifact_env="ROCM_MINICPMO_DUPLEX_ARTIFACT_DIR",
            job_id_prefix="minicpmo-duplex-guard",
            command_fragment='pytest -s -v "$${nodes[@]}"',
        ),
        _JunitGuardJob(
            expected_tests=4,
            step_label="Qwen-Image Expansion 1 GPU",
            expected_message="Expected exactly four executed Qwen-Image expansion 1-GPU tests",
            artifact_env="ROCM_QWEN_IMAGE_EXPANSION_1GPU_ARTIFACT_DIR",
            job_id_prefix="qwen-image-expansion-1gpu-guard",
            command_fragment='pytest -s -v "$${nodes[@]}"',
        ),
        _JunitGuardJob(
            expected_tests=5,
            step_label="Qwen-Image Expansion 2 GPU",
            expected_message="Expected exactly five executed Qwen-Image expansion 2-GPU tests",
            artifact_env="ROCM_QWEN_IMAGE_EXPANSION_2GPU_ARTIFACT_DIR",
            job_id_prefix="qwen-image-expansion-2gpu-guard",
            command_fragment='pytest -s -v "$${nodes[@]}"',
        ),
        _JunitGuardJob(
            expected_tests=8,
            step_label="Omni Model Test Qwen2-5-Omni",
            expected_message="Expected exactly eight executed Qwen2.5-Omni MERGE tests",
            artifact_env="ROCM_QWEN25_OMNI_MERGE_ARTIFACT_DIR",
            job_id_prefix="qwen25-omni-merge-guard",
            pipeline_path=AMD_MERGE_PIPELINE,
        ),
        _JunitGuardJob(
            expected_tests=6,
            step_label="Wan2.2 Function 1 GPU",
            expected_message="Expected exactly six executed Wan2.2 function 1-GPU tests",
            artifact_env="ROCM_WAN22_FN_ARTIFACT_DIR",
            job_id_prefix="wan22-function-1gpu-guard",
            command_fragment='pytest -s -v "$${nodes[@]}"',
        ),
        _JunitGuardJob(
            expected_tests=15,
            step_label="Wan2.2 Function 2 GPU",
            expected_message="Expected exactly fifteen executed Wan2.2 function 2-GPU tests",
            artifact_env="ROCM_WAN22_FN_ARTIFACT_DIR",
            job_id_prefix="wan22-function-2gpu-guard",
            command_fragment='pytest -s -v "$${nodes[@]}"',
        ),
        _JunitGuardJob(
            expected_tests=1,
            step_label="Qwen3-Omni SHM Leak Test",
            expected_message="Expected exactly one executed Qwen3-Omni SHM leak test",
            artifact_env="ROCM_QWEN3_OMNI_SHM_ARTIFACT_DIR",
            job_id_prefix="qwen3-omni-shm-guard",
            pipeline_path=AMD_MERGE_PIPELINE,
        ),
        _JunitGuardJob(
            expected_tests=8,
            step_label="Omni Model Test Qwen3-Omni",
            expected_message="Expected exactly 8 executed Qwen3-Omni READY tests",
            artifact_env="ROCM_QWEN3_OMNI_READY_ARTIFACT_DIR",
            job_id_prefix="qwen3-omni-ready-guard",
            pipeline_path=AMD_READY_PIPELINE,
        ),
        *[
            _JunitGuardJob(
                step_label=step_label,
                expected_tests=expected_tests,
                expected_message=expected_message,
                artifact_env=artifact_env,
                job_id_prefix=step_label.lower().replace(" ", "-"),
            )
            for step_label, _node, expected_tests, _dependency_key, _artifacts, artifact_env, expected_message in ENTRYPOINTS_FULL_NIGHTLY_JOBS
        ],
        _JunitGuardJob(
            expected_tests=2,
            step_label="ROCm · MiniCPM-o 4.5 Offline Coverage",
            expected_message="Expected exactly two executed MiniCPM-o offline tests",
            artifact_env="ROCM_MINICPMO_OFFLINE_ARTIFACT_DIR",
            job_id_prefix="minicpmo-ready-offline-guard",
            pipeline_path=AMD_READY_PIPELINE,
            command_fragment='pytest -s -v "$${nodes[@]}"',
        ),
        _JunitGuardJob(
            expected_tests=3,
            step_label="ROCm · MiniCPM-o 4.5 Online Coverage",
            expected_message="Expected exactly three executed MiniCPM-o online tests",
            artifact_env="ROCM_MINICPMO_ONLINE_ARTIFACT_DIR",
            job_id_prefix="minicpmo-ready-online-guard",
            pipeline_path=AMD_READY_PIPELINE,
            command_fragment='pytest -s -v "$${nodes[@]}"',
        ),
        _JunitGuardJob(
            expected_tests=2,
            step_label="ROCm · MiniCPM-o 4.5 Duplex Coverage",
            expected_message="Expected exactly two executed MiniCPM-o duplex tests",
            artifact_env="ROCM_MINICPMO_DUPLEX_ARTIFACT_DIR",
            job_id_prefix="minicpmo-ready-duplex-guard",
            pipeline_path=AMD_READY_PIPELINE,
            command_fragment='pytest -s -v "$${nodes[@]}"',
        ),
        _JunitGuardJob(
            expected_tests=1,
            step_label=_CUSTOMVOICE_MERGE_LABEL,
            expected_message="Expected exactly one executed Qwen3-TTS CustomVoice MERGE test",
            artifact_env="ROCM_QWEN3_TTS_CUSTOMVOICE_MERGE_ARTIFACT_DIR",
            job_id_prefix="customvoice-merge-guard",
            pipeline_path=AMD_MERGE_PIPELINE,
            command_fragment='pytest -s -v -ra "$$TEST"',
            extra_env={"BUILDKITE_PARALLEL_JOB": "3"},
        ),
        _JunitGuardJob(
            expected_tests=1,
            step_label="ROCm · VeRL-Omni Generate GPU Test",
            expected_message=_VERL_GENERATE_JUNIT_MESSAGE,
            artifact_env="ROCM_VERL_GENERATE_ARTIFACT_DIR",
            job_id_prefix="verl-generate-ready-guard",
            pipeline_path=AMD_READY_PIPELINE,
            command_fragment="pytest -s -v tests/e2e/features/rlhf_test/test_verl_omni_e2e.py",
        ),
        _JunitGuardJob(
            expected_tests=2,
            step_label=_DISTRIBUTED_BUFFER_READY_LABEL,
            expected_message=_DISTRIBUTED_BUFFER_JUNIT_MESSAGE,
            artifact_env="ROCM_DISTRIBUTED_BUFFER_ARTIFACT_DIR",
            job_id_prefix="distributed-buffer-ready-guard",
            pipeline_path=AMD_READY_PIPELINE,
            command_fragment='pytest -s -v "$${nodes[@]}"',
        ),
        _JunitGuardJob(
            expected_tests=17,
            step_label="ROCm · Diffusion Device-Reduction GPU Test",
            expected_message=_DEVICE_REDUCTION_JUNIT_MESSAGE,
            artifact_env="ROCM_DEVICE_REDUCTION_ARTIFACT_DIR",
            job_id_prefix="device-reduction-ready-guard",
            pipeline_path=AMD_READY_PIPELINE,
            command_fragment="pytest -s -v",
        ),
        _JunitGuardJob(
            expected_tests=17,
            step_label="ROCm · One-Card Worker GPU Test",
            expected_message="Expected exactly 17 executed one-card worker GPU tests",
            artifact_env="WORKER_READY_ARTIFACT_DIR",
            job_id_prefix="worker-ready-guard",
            pipeline_path=AMD_READY_PIPELINE,
            command_fragment="pytest -s -v",
        ),
        _JunitGuardJob(
            expected_tests=6,
            step_label="ROCm · One-Card Worker Copy Test",
            expected_message="Expected exactly 6 executed one-card worker copy tests",
            artifact_env="WORKER_COPY_ARTIFACT_DIR",
            job_id_prefix="worker-copy-ready-guard",
            pipeline_path=AMD_READY_PIPELINE,
            command_fragment="pytest -s -v",
        ),
    ],
    ids=lambda job: job.job_id_prefix,
)
@pytest.mark.parametrize(
    ("pytest_status", "tests_override", "skipped", "timeout_status", "expected_status"),
    [
        (0, None, 0, None, 0),
        (0, None, 1, None, 5),
        (0, 0, 0, None, 5),
        (1, None, 0, None, 1),
        (0, None, 0, 124, 124),
    ],
    ids=("pass", "skipped", "zero-tests", "pytest-failure", "timeout"),
)
def test_pipeline_executes_junit_guard_before_exit(
    tmp_path: Path,
    job: _JunitGuardJob,
    pytest_status: int,
    tests_override: int | None,
    skipped: int,
    timeout_status: int | None,
    expected_status: int,
) -> None:
    _assert_nightly_junit_guard(
        tmp_path,
        pipeline_path=job.pipeline_path,
        step_label=job.step_label,
        command_fragment=job.command_fragment,
        expected_message=job.expected_message,
        artifact_env=job.artifact_env,
        job_id_prefix=job.job_id_prefix,
        pytest_status=pytest_status,
        tests=job.expected_tests if tests_override is None else tests_override,
        skipped=skipped,
        timeout_status=timeout_status,
        expected_status=expected_status,
        extra_env=job.extra_env,
    )
