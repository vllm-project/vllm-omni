# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Common definitions for controlling what tests run where.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum, auto
from typing import Any, NamedTuple, TypeAlias

from pytest import MarkDecorator

from vllm_omni.inputs.data import OmniPromptType, OmniSamplingParams, OmniTextPrompt

PromptFormatter: TypeAlias = Callable[[OmniTextPrompt, str], OmniPromptType]

# All builder funcs take no params and return a path
TinyDiffusionBuilder: TypeAlias = Callable[[], str]


class ModelAccs(StrEnum):
    """Supported acceleration types / test settings for all model types."""

    HSDP = auto()
    TENSOR_PARALLEL = auto()
    PIPELINE_PARALLEL = auto()
    CPU_OFFLOAD = auto()
    LAYERWISE_OFFLOAD = auto()

    TEA_CACHE = auto()
    CACHE_DIT = auto()
    SEQUENCE_PARALLEL = auto()
    CFG_PARALLEL = auto()
    VAE_PATCH_PARALLEL = auto()


class ModelTypeMarker(StrEnum):
    """Model type markers for pytest parametrization."""

    DIFFUSION = auto()
    OMNI = auto()
    TTS = auto()


class ModelTasks(StrEnum):
    """Supported model tasks, regardlses of the underlying model architecture."""

    TEXT_TO_TEXT = auto()
    MM_TO_TEXT = auto()  # Text + Other Modalities
    TEXT_TO_IMAGE = auto()
    IMAGE_TO_IMAGE = auto()  # Online coverage includes chat completions and /v1/images/edits
    IMAGE_TO_VIDEO = auto()
    TEXT_TO_VIDEO = auto()
    TEXT_TO_AUDIO = auto()


@dataclass
class AccelerationDescriptor:
    """Describes how to enable an acceleration for both offline / online cases,
    as well as how many devices will be leveraged."""

    omni_kwargs: dict[str, Any]
    omni_parallel_kwargs: dict[str, Any]
    device_count_key: str | None
    cli_args: list[str]
    required_markers: None | ModelTypeMarker = None


class ModelTestOpts(NamedTuple):
    """Configuration for one Diffusion model's tests."""

    # HF model name for real-weight tests (advanced_model / full_model level).
    # For now, whether we use the real weights vs tiny weights in the common tests
    # depends on the run level.
    # A callable may assemble native assets in a temporary directory; the fixture
    # removes that directory after the tests, so it must not return a cache root.
    model: str | Callable[[], str]

    # Creates a tiny model for the given architecture. We should always use tiny
    # model weights for tests that do not require us to check the model quality.
    builder: TinyDiffusionBuilder

    # Actual tasks which controls the tests actually run
    supported_tasks: list[ModelTasks]

    # Function module marker applied per-test-case via parametrization.
    # Set to ModelTypeMarker.OMNI or ModelTypeMarker.TTS for non-diffusion models.
    model_type_marker: ModelTypeMarker

    # Additional acceleration groups to run beyond the base case (no acceleration).
    # The base case is always run for every model in the test settings. None means
    # we only run the base case.
    extra_test_groups: list[list[ModelAccs]] | None = None

    # Pytest Marks for this model. This may be useful for selecting which models
    # we want to run where, similar to the way vLLM's multimodal tests mark some
    # as core models to always run in the CI.
    # Example: https://github.com/vllm-project/vllm/blob/v0.23.0/tests/models/multimodal/generation/test_common.py#L131
    marks: list[MarkDecorator] | None = None

    # Whether multi-device groups should receive native ROCm hardware marks.
    # Keep this False for models whose runtime path is not yet qualified on ROCm.
    rocm_multigpu: bool = True

    # Whether one-card groups should receive native ROCm hardware marks.
    # Keep this False when the one-card path is unqualified on MI325.
    rocm_base: bool = True

    # When True (default), online tests only run the base case (no accelerations).
    # When False, online tests run all test_groups, same as offline. This should be
    # True unless there is a good reason for it not to be, because the execution of
    # the acceleration should be the same on both codepaths, and CLI parsing etc should
    # be tested by tests adding the acceleration, and not per model.
    online_base_only: bool = True

    # Additional checks to run for the base case.
    check_multi_output: bool = True  # Runs multiple generations in one request
    check_determinism: bool = True  # Runs 2 generations with the same seed and check determinism

    # For IMAGE_TO_VIDEO, also run a T2V request and assert the outputs differ, to catch a
    # silently dropped input image. Only valid for unified text/image pipelines (e.g. LTX2);
    # set False for pipelines that mandate an image and fail closed without one (SANA-Video I2V).
    check_i2v_t2v_divergence: bool = True

    # Native single-file models: builders/resolvers return the containing directory.
    checkpoint_filename: str | None = None

    # Optional engine startup deadline for offline tests whose cold initialization
    # is known to exceed the default on supported hardware.
    offline_init_timeout_s: int | None = None

    prompt_formatter: PromptFormatter | None = None

    # Overrides for model tasks to sampling params, since multistage models
    # should be able to customized these in a way that makes sense.
    sampling_params: dict[ModelTasks, list[OmniSamplingParams]] | None = None


### Maps all descriptors to omni init settings
ACC_DESCRIPTORS: dict[ModelAccs, AccelerationDescriptor] = {
    # Currently, accelerations can only be enabled for single-stage diffusion models.
    # TODO: to generalize this, we need a few things.
    # - For multistage, parallelism device counts need to be correct and should be
    #   settable per stage to avoid compute waste.
    # - For flags that are ambiguous, e.g., cpu offload, they need to be handled correctly
    #   for the diffusion / non diffusion case, because semantics change.
    # - Parallelism in the offline case needs to build the right config, since it's currently
    #   always building the parallel config for diffusion
    ModelAccs.HSDP: AccelerationDescriptor(
        omni_kwargs={},
        omni_parallel_kwargs={"use_hsdp": True, "hsdp_shard_size": 2},
        device_count_key="hsdp_shard_size",
        cli_args=["--use-hsdp", "--hsdp-shard-size", "2"],
        required_markers=ModelTypeMarker.DIFFUSION,
    ),
    ModelAccs.TENSOR_PARALLEL: AccelerationDescriptor(
        omni_kwargs={},
        omni_parallel_kwargs={"tensor_parallel_size": 2},
        device_count_key="tensor_parallel_size",
        cli_args=["--tensor-parallel-size", "2"],
        required_markers=ModelTypeMarker.DIFFUSION,
    ),
    ModelAccs.PIPELINE_PARALLEL: AccelerationDescriptor(
        omni_kwargs={},
        omni_parallel_kwargs={"pipeline_parallel_size": 2},
        device_count_key="pipeline_parallel_size",
        cli_args=["--pipeline-parallel-size", "2"],
        required_markers=ModelTypeMarker.DIFFUSION,
    ),
    ModelAccs.CPU_OFFLOAD: AccelerationDescriptor(
        omni_kwargs={"enable_cpu_offload": True},
        omni_parallel_kwargs={},
        device_count_key=None,
        cli_args=["--enable-cpu-offload"],
        required_markers=ModelTypeMarker.DIFFUSION,
    ),
    ModelAccs.LAYERWISE_OFFLOAD: AccelerationDescriptor(
        omni_kwargs={"enable_layerwise_offload": True},
        omni_parallel_kwargs={},
        device_count_key=None,
        cli_args=["--enable-layerwise-offload"],
        required_markers=ModelTypeMarker.DIFFUSION,
    ),
    ModelAccs.TEA_CACHE: AccelerationDescriptor(
        omni_kwargs={"cache_backend": "tea_cache"},
        omni_parallel_kwargs={},
        device_count_key=None,
        cli_args=["--cache-backend", "tea_cache"],
        required_markers=ModelTypeMarker.DIFFUSION,
    ),
    ModelAccs.CACHE_DIT: AccelerationDescriptor(
        omni_kwargs={"cache_backend": "cache_dit"},
        omni_parallel_kwargs={},
        device_count_key=None,
        cli_args=["--cache-backend", "cache_dit"],
        required_markers=ModelTypeMarker.DIFFUSION,
    ),
    ModelAccs.SEQUENCE_PARALLEL: AccelerationDescriptor(
        omni_kwargs={},
        omni_parallel_kwargs={"ulysses_degree": 2},
        device_count_key="ulysses_degree",
        cli_args=["--usp", "2"],
        required_markers=ModelTypeMarker.DIFFUSION,
    ),
    ModelAccs.CFG_PARALLEL: AccelerationDescriptor(
        omni_kwargs={},
        omni_parallel_kwargs={"cfg_parallel_size": 2},
        device_count_key="cfg_parallel_size",
        cli_args=["--cfg-parallel-size", "2"],
        required_markers=ModelTypeMarker.DIFFUSION,
    ),
    ModelAccs.VAE_PATCH_PARALLEL: AccelerationDescriptor(
        omni_kwargs={"vae_use_tiling": True},
        omni_parallel_kwargs={"vae_patch_parallel_size": 2},
        device_count_key="vae_patch_parallel_size",
        cli_args=["--vae-use-tiling", "--vae-patch-parallel-size", "2"],
        required_markers=ModelTypeMarker.DIFFUSION,
    ),
}
