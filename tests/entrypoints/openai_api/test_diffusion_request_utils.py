# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_omni.entrypoints.openai.diffusion_request_utils import (
    _DiffusionRequestBounds,
    apply_normalized_diffusion_request_extra_args,
    bound_diffusion_stage_args,
    normalize_diffusion_request_args,
)
from vllm_omni.entrypoints.openai.protocol.videos import VideoGenerationRequest
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

REQUEST_SOURCES = (
    "root.declared",
    "root.extra_args",
    "root.extra_params",
    "nested.declared",
    "nested.extra_args",
    "nested.extra_params",
)


def _source_args(source: str, value: object) -> dict[str, object]:
    scope, container = source.split(".")
    payload = {"solver": value} if container == "declared" else {container: {"solver": value}}
    kwargs: dict[str, object] = {scope: payload}
    if container == "declared":
        kwargs["registered_extra_fields"] = {"solver"}
    return kwargs


@pytest.mark.parametrize("source", REQUEST_SOURCES)
@pytest.mark.parametrize(("value", "expected"), [("ddim", "ddim"), (None, "euler")])
def test_normalizer_routes_values_without_erasing_defaults(
    source: str,
    value: object,
    expected: str,
) -> None:
    normalized, _ = normalize_diffusion_request_args(**_source_args(source, value))
    sampling_params = OmniDiffusionSamplingParams(
        extra_args={"solver": "euler", "stage_default": True},
    )
    apply_normalized_diffusion_request_extra_args(sampling_params, normalized)

    assert sampling_params.extra_args == {"solver": expected, "stage_default": True}


def test_non_overlapping_legacy_and_canonical_values_are_merged(mocker) -> None:
    warning_once = mocker.patch("vllm_omni.entrypoints.openai.diffusion_request_utils.logger.warning_once")

    normalized, _ = normalize_diffusion_request_args(
        root={"extra_args": {"cfg_text_scale": 7.0}},
        nested={"extra_params": {"sample_solver": "euler"}},
    )

    assert normalized == {"cfg_text_scale": 7.0, "sample_solver": "euler"}
    warning_once.assert_called_once()


@pytest.mark.parametrize(
    "kwargs, expected_sources",
    [
        (
            {
                "root": {"seed": 1, "extra_args": {"seed": 2}},
                "serving_root_fields": {"seed"},
            },
            "request.seed, request.extra_args.seed",
        ),
        (
            {
                "root": {"cfg_scale": 7.0},
                "nested": {"true_cfg_scale": 2.0},
                "serving_root_fields": {"true_cfg_scale"},
                "root_field_aliases": {"cfg_scale": "true_cfg_scale"},
            },
            "request.cfg_scale, request.extra_body.true_cfg_scale",
        ),
        (
            {
                "root": {
                    "extra_args": {"solver": "euler"},
                    "extra_params": {"solver": "ddim"},
                }
            },
            "request.extra_args.solver, request.extra_params.solver",
        ),
        (
            {
                "root": {"cfg_text_scale": 7.0},
                "nested": {"extra_args": {"cfg_text_scale": 8.0}},
                "registered_extra_fields": {"cfg_text_scale"},
            },
            "request.cfg_text_scale, request.extra_body.extra_args.cfg_text_scale",
        ),
    ],
)
def test_duplicate_sources_are_rejected(
    kwargs: dict[str, object],
    expected_sources: str,
    mocker,
) -> None:
    warning_once = mocker.patch("vllm_omni.entrypoints.openai.diffusion_request_utils.logger.warning_once")

    with pytest.raises(ValueError, match=expected_sources):
        normalize_diffusion_request_args(**kwargs)

    warning_once.assert_not_called()


@pytest.mark.parametrize(
    ("scope", "name"),
    (
        ("root", "extra_args"),
        ("root", "extra_params"),
        ("nested", "extra_args"),
        ("nested", "extra_params"),
    ),
)
def test_public_containers_must_be_objects(scope: str, name: str) -> None:
    with pytest.raises(ValueError, match="must be a JSON object"):
        normalize_diffusion_request_args(**{scope: {name: ["not", "an", "object"]}})


def test_container_keys_must_be_strings() -> None:
    with pytest.raises(ValueError, match="must be a JSON object with string keys"):
        normalize_diffusion_request_args(root={"extra_args": {1: "invalid"}})


_INT64_MAX = 2**63 - 1
COMMON_FIELD_BOUNDS = (
    ("height", 1, _INT64_MAX),
    ("width", 1, _INT64_MAX),
    ("num_frames", 1, _INT64_MAX),
    ("num_outputs_per_prompt", 1, 10),
    ("num_inference_steps", 1, 200),
    ("guidance_scale", 0.0, 20.0),
    ("guidance_scale_2", 0.0, 20.0),
    ("true_cfg_scale", 0.0, 20.0),
    ("seed", -(2**63), _INT64_MAX),
)
COMMON_FIELDS = {name for name, _, _ in COMMON_FIELD_BOUNDS}


def test_common_field_bounds_match_video_generation_request() -> None:
    for name, field in _DiffusionRequestBounds.model_fields.items():
        video_field = VideoGenerationRequest.model_fields[name]
        for attr in ("annotation", "default", "metadata"):
            assert getattr(field, attr) == getattr(video_field, attr), (name, attr)


@pytest.mark.parametrize(("name", "low", "high"), COMMON_FIELD_BOUNDS)
@pytest.mark.parametrize("scope", ["root", "nested"])
def test_common_fields_are_bounded(scope: str, name: str, low: int | float, high: int | float) -> None:
    for value in (low, high):
        _, request_args = normalize_diffusion_request_args(**{scope: {name: value}}, serving_root_fields=COMMON_FIELDS)
        assert request_args == {name: value}
    for value in (low - 1, high + 1):
        with pytest.raises(ValueError, match=name):
            normalize_diffusion_request_args(**{scope: {name: value}}, serving_root_fields=COMMON_FIELDS)


@pytest.mark.parametrize(
    ("root", "name"),
    [
        ({"num_inference_steps": 7.5}, "num_inference_steps"),
        ({"num_inference_steps": "many"}, "num_inference_steps"),
        ({"guidance_scale": float("nan")}, "guidance_scale"),
        ({"guidance_scale": float("inf")}, "guidance_scale"),
        ({"cfg_scale": 21.0}, "true_cfg_scale"),
        ({"num_outputs_per_prompt": None}, "num_outputs_per_prompt"),
        ({"extra_args": {"seed": 2**63}}, "seed"),
    ],
)
def test_common_fields_reject_invalid_values(root: dict[str, object], name: str) -> None:
    with pytest.raises(ValueError, match=name):
        normalize_diffusion_request_args(
            root=root,
            serving_root_fields=COMMON_FIELDS,
            root_field_aliases={"cfg_scale": "true_cfg_scale"},
        )


@pytest.mark.parametrize(("name", "value", "expected"), [("num_inference_steps", "20", 20), ("guidance_scale", 7, 7.0)])
@pytest.mark.parametrize("scope", ["root", "extra_args"])
def test_common_fields_are_converted(scope: str, name: str, value: object, expected: object) -> None:
    root = {name: value} if scope == "root" else {"extra_args": {name: value}}
    normalized_extra_args, request_args = normalize_diffusion_request_args(root=root, serving_root_fields=COMMON_FIELDS)

    args = request_args if scope == "root" else normalized_extra_args
    assert args == {name: expected}
    assert type(args[name]) is type(expected)


def test_diffusion_stage_args_are_bounded_in_place() -> None:
    stage_configs = [SimpleNamespace(stage_type="llm"), SimpleNamespace(stage_type="diffusion")]
    stage_args_list = [{"seed": 2**70}, {"num_inference_steps": "20", "extra_args": {"seed": "0", "solver": "ddim"}}]

    bound_diffusion_stage_args(stage_configs, stage_args_list)

    assert stage_args_list == [
        {"seed": 2**70},
        {"num_inference_steps": 20, "extra_args": {"seed": 0, "solver": "ddim"}},
    ]


@pytest.mark.parametrize("stage_args_list", [1, True])
def test_non_list_diffusion_stage_args_are_ignored(stage_args_list: object) -> None:
    bound_diffusion_stage_args([SimpleNamespace(stage_type="diffusion")], stage_args_list)


@pytest.mark.parametrize(
    ("stage_args", "name"),
    [
        ({"num_inference_steps": 201}, "num_inference_steps"),
        ({"num_outputs_per_prompt": None}, "num_outputs_per_prompt"),
        ({"extra_args": {"seed": 2**63}}, "seed"),
    ],
)
def test_diffusion_stage_args_reject_invalid_values(stage_args: dict[str, object], name: str) -> None:
    with pytest.raises(ValueError, match=name):
        bound_diffusion_stage_args([SimpleNamespace(stage_type="diffusion")], [stage_args])
