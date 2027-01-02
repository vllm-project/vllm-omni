# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for diffusion sampling params coercion."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict
from typing import Any, NamedTuple

import msgspec
import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams

from vllm_omni.diffusion.attention.schedule import InvalidAttentionScheduleError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _sampling_params(*, seed: int | None = None, extra_args: dict[str, Any] | None = None) -> SamplingParams:
    return SamplingParams(max_tokens=1, seed=seed, extra_args=extra_args)


def test_from_params_returns_existing_omni_params() -> None:
    params = OmniDiffusionSamplingParams(num_inference_steps=20)

    converted = OmniDiffusionSamplingParams.from_params(params)

    assert converted is params


@pytest.mark.parametrize("quality", ["lossless", "high"])
def test_quality_accepts_supported_request_levels(quality: str) -> None:
    params = OmniDiffusionSamplingParams(quality=quality)

    assert params.quality == quality


def test_quality_defaults_to_model_owned_policy() -> None:
    params = OmniDiffusionSamplingParams()
    assert params.quality is None


def test_quality_rejects_unsupported_request_level() -> None:
    with pytest.raises(ValueError, match="quality must be one of"):
        OmniDiffusionSamplingParams(quality="medium")


def test_from_params_converts_sampling_params_seed_and_known_extra_args() -> None:
    params = _sampling_params(
        seed=1234,
        extra_args={
            "num_inference_steps": 50,
            "height": 1024,
            "width": 768,
            "guidance_scale": 7.5,
            "quality": "high",
        },
    )

    converted = OmniDiffusionSamplingParams.from_params(params)

    assert converted.seed == 1234
    assert converted.num_inference_steps == 50
    assert converted.height == 1024
    assert converted.width == 768
    assert converted.guidance_scale == 7.5
    assert converted.quality == "high"
    assert converted.extra_args == {}


def test_from_params_preserves_unknown_extra_args() -> None:
    params = _sampling_params(
        extra_args={
            "height": 512,
            "pipeline_specific": "kept",
        },
    )

    converted = OmniDiffusionSamplingParams.from_params(params)

    assert converted.height == 512
    assert converted.extra_args == {"pipeline_specific": "kept"}


def test_from_params_rejects_unsupported_types() -> None:
    with pytest.raises(TypeError, match="Diffusion stage requires OmniDiffusionSamplingParams"):
        OmniDiffusionSamplingParams.from_params({"height": 512})


@pytest.mark.parametrize(
    "field,value",
    [
        ("streaming_max_output_bytes", 0),
        ("streaming_max_output_bytes", True),
        ("streaming_max_output_bytes", 1.5),
        ("streaming_idle_timeout_s", 0),
        ("streaming_idle_timeout_s", True),
        ("streaming_idle_timeout_s", float("inf")),
        ("streaming_idle_timeout_s", float("nan")),
    ],
)
def test_streaming_resource_limits_reject_invalid_values(field, value):
    with pytest.raises(ValueError, match=field):
        OmniDiffusionSamplingParams(**{field: value})


# Both schedule fields go through absorb_attention_schedule_extra_args; each has one non-empty example.
_SCHEDULES = {
    "attention_schedule": [{"start": 3, "end": 6, "profile": "sparse"}],
    "attention_sigma_schedule": [{"low": 0.2, "high": 0.6, "profile": "sparse"}],
}
_FIELDS = pytest.mark.parametrize("field", sorted(_SCHEDULES))


@_FIELDS
@pytest.mark.parametrize("kind", ["inherit", "disabled", "set"])
def test_attention_schedule_typed_and_extra_args_inputs_match(field, kind):
    schedule = {"inherit": None, "disabled": [], "set": _SCHEDULES[field]}[kind]
    typed = OmniDiffusionSamplingParams(**{field: copy.deepcopy(schedule)})
    extra = {field: copy.deepcopy(schedule), "pipeline_specific": "kept"}
    saved = copy.deepcopy(extra)
    nested = OmniDiffusionSamplingParams(extra_args=extra)
    plain = OmniDiffusionSamplingParams.from_params(_sampling_params(extra_args=extra))

    assert getattr(typed, field) == getattr(nested, field) == getattr(plain, field)
    assert nested.extra_args == plain.extra_args == {"pipeline_specific": "kept"}
    assert extra == saved
    assert (getattr(typed, field) is None) == (schedule is None)
    if schedule == []:
        assert getattr(typed, field) == ()


@_FIELDS
def test_attention_schedule_copies_input_and_survives_transport(field):
    source = copy.deepcopy(_SCHEDULES[field])
    params = OmniDiffusionSamplingParams(**{field: source})
    expected = OmniDiffusionSamplingParams(**{field: _SCHEDULES[field]})
    source[0]["profile"] = "changed"
    source.clear()

    assert getattr(params, field) == getattr(expected, field)
    for restored in (
        params.clone(),
        OmniDiffusionSamplingParams(**msgspec.msgpack.decode(msgspec.msgpack.encode(params))),
        OmniDiffusionSamplingParams(**json.loads(json.dumps(asdict(params)))),
    ):
        assert getattr(restored, field) == getattr(params, field)
        assert restored is not params


@_FIELDS
def test_attention_schedule_accepts_equal_duplicate_sources(field):
    source = _SCHEDULES[field]
    params = OmniDiffusionSamplingParams(**{field: source}, extra_args={field: source})
    assert getattr(params, field)[0].profile == "sparse"
    assert field not in params.extra_args


@_FIELDS
def test_attention_schedule_rejects_conflicting_duplicate_sources(field):
    with pytest.raises(ValueError, match=f"conflicting {field} values"):
        OmniDiffusionSamplingParams(**{field: []}, extra_args={field: _SCHEDULES[field]})


@_FIELDS
@pytest.mark.parametrize("kind", ["inherit", "disabled", "set"])
def test_null_extra_args_schedule_keeps_the_typed_value(field, kind):
    # null means the same as an omitted key: it neither conflicts with nor clears the typed value.
    typed = {"inherit": None, "disabled": [], "set": _SCHEDULES[field]}[kind]
    params = OmniDiffusionSamplingParams(**{field: copy.deepcopy(typed)}, extra_args={field: None, "other": 1})

    assert getattr(params, field) == getattr(OmniDiffusionSamplingParams(**{field: typed}), field)
    assert params.extra_args == {"other": 1}


def test_attention_schedule_rejects_request_profile_definitions():
    with pytest.raises(InvalidAttentionScheduleError, match="attention_schedule"):
        OmniDiffusionSamplingParams(extra_args={"attention_schedule": {"profiles": {"new": {}}}})


def test_from_params_merges_nested_and_flat_extra_args() -> None:
    nested = {"custom": 1}
    params = _sampling_params(
        extra_args={
            "height": 512,
            "extra_args": nested,
            "pipeline_specific": "kept",
        },
    )

    converted = OmniDiffusionSamplingParams.from_params(params)

    assert converted.height == 512
    assert converted.extra_args == {"custom": 1, "pipeline_specific": "kept"}
    assert nested == {"custom": 1}


def test_from_params_accepts_equal_duplicate_extra_args() -> None:
    params = _sampling_params(extra_args={"extra_args": {"custom": 1}, "custom": 1})

    converted = OmniDiffusionSamplingParams.from_params(params)

    assert converted.extra_args == {"custom": 1}


@pytest.mark.parametrize(
    ("nested_val", "flat_val"),
    [
        (1, 2),
        (True, 1),
        (1, True),
        (False, 0),
        (float("nan"), float("nan")),
    ],
)
def test_from_params_rejects_conflicting_extra_args(nested_val: Any, flat_val: Any) -> None:
    params = _sampling_params(extra_args={"extra_args": {"custom": nested_val}, "custom": flat_val})

    with pytest.raises(ValueError, match="conflicting 'custom' values"):
        OmniDiffusionSamplingParams.from_params(params)


@pytest.mark.parametrize(
    "kind",
    [
        "same_tensor",
        "same_nested_tensor",
        "equal_tensors",
        "same_nan_tensor",
        "equal_scalar_tensors",
        "equal_empty_tensors",
        "same_ndarray",
        "equal_ndarrays",
        "same_nan_ndarray",
    ],
)
def test_from_params_accepts_equal_duplicate_tensor_and_array_extra_args(kind: str) -> None:
    same_object = kind in {
        "same_tensor",
        "same_nested_tensor",
        "same_nan_tensor",
        "same_ndarray",
        "same_nan_ndarray",
    }
    if kind == "same_tensor":
        nested_val: Any = torch.zeros((1, 4, 32), dtype=torch.float32)
        flat_val: Any = nested_val
    elif kind == "same_nested_tensor":
        nested_val = torch.nested.nested_tensor([torch.zeros(2), torch.zeros(3)], dtype=torch.float32)
        flat_val = nested_val
    elif kind == "equal_tensors":
        nested_val = torch.zeros((1, 4, 32), dtype=torch.float32)
        flat_val = torch.zeros((1, 4, 32), dtype=torch.float32)
    elif kind == "same_nan_tensor":
        nested_val = torch.tensor([1.0, float("nan")], dtype=torch.float32)
        flat_val = nested_val
    elif kind == "equal_scalar_tensors":
        nested_val = torch.tensor(1.5, dtype=torch.float32)
        flat_val = torch.tensor(1.5, dtype=torch.float32)
    elif kind == "equal_empty_tensors":
        nested_val = torch.empty((0, 4), dtype=torch.float32)
        flat_val = torch.empty((0, 4), dtype=torch.float32)
    elif kind == "same_ndarray":
        nested_val = np.zeros((2, 3), dtype=np.float32)
        flat_val = nested_val
    elif kind == "same_nan_ndarray":
        nested_val = np.array([1.0, np.nan], dtype=np.float32)
        flat_val = nested_val
    else:
        nested_val = np.zeros((2, 3), dtype=np.float32)
        flat_val = np.zeros((2, 3), dtype=np.float32)

    if same_object:
        assert nested_val is flat_val
    else:
        assert nested_val is not flat_val

    nested = {"noise": nested_val}
    params = _sampling_params(extra_args={"extra_args": nested, "noise": flat_val})

    converted = OmniDiffusionSamplingParams.from_params(params)

    result = converted.extra_args["noise"]
    if isinstance(flat_val, torch.Tensor):
        assert isinstance(result, torch.Tensor)
        assert result.dtype == flat_val.dtype
        assert result.device == flat_val.device
        if same_object:
            assert result is nested_val
            if not result.is_nested:
                assert result.shape == flat_val.shape
        else:
            assert result is flat_val
            assert result is not nested_val
            assert result.shape == flat_val.shape
            assert torch.equal(result, nested_val)
    else:
        assert isinstance(result, np.ndarray)
        assert result.shape == flat_val.shape
        assert result.dtype == flat_val.dtype
        if same_object:
            assert result is nested_val
        else:
            assert result is flat_val
            assert result is not nested_val
            assert np.array_equal(result, nested_val)
    assert list(nested.keys()) == ["noise"]
    assert nested["noise"] is nested_val


@pytest.mark.parametrize(
    ("nested_val", "flat_val"),
    [
        (torch.zeros((1, 4, 32), dtype=torch.float32), torch.ones((1, 4, 32), dtype=torch.float32)),
        (torch.zeros((1, 4, 32), dtype=torch.float32), torch.zeros((1, 4, 16), dtype=torch.float32)),
        (torch.tensor([1, 2], dtype=torch.int64), torch.tensor([1, 2], dtype=torch.float32)),
        (torch.tensor([True, False]), torch.tensor([1, 0], dtype=torch.int64)),
        (torch.empty((2,), device="meta"), torch.empty((2,), device="cpu")),
        (torch.empty((2,), device="meta"), torch.empty((2,), device="meta")),
        (
            torch.tensor([1.0, float("nan")], dtype=torch.float32),
            torch.tensor([1.0, float("nan")], dtype=torch.float32),
        ),
        (torch.tensor(1.0, dtype=torch.float32), torch.tensor(2.0, dtype=torch.float32)),
        (torch.empty((0, 4), dtype=torch.float32), torch.empty((0, 3), dtype=torch.float32)),
        (torch.tensor([1.0, 2.0], dtype=torch.float32), 1),
        (torch.tensor([1.0, 2.0], dtype=torch.float32), [1.0, 2.0]),
        (torch.tensor([1.0, 2.0], dtype=torch.float32), None),
        (torch.tensor(1, dtype=torch.int64), 1),
        (torch.tensor(True), True),
        (np.zeros((2, 3), dtype=np.float32), np.ones((2, 3), dtype=np.float32)),
        (np.array([True, False]), np.array([1, 0], dtype=np.int64)),
        (np.array([1.0, 2.0], dtype=np.float32), [1.0, 2.0]),
    ],
)
def test_from_params_rejects_conflicting_tensor_and_array_extra_args(nested_val: Any, flat_val: Any) -> None:
    params = _sampling_params(extra_args={"extra_args": {"noise": nested_val}, "noise": flat_val})

    with pytest.raises(ValueError, match="conflicting 'noise' values in extra_args"):
        OmniDiffusionSamplingParams.from_params(params)


@pytest.mark.parametrize(
    ("nested_val", "flat_val"),
    [
        (
            torch.nested.nested_tensor([torch.zeros(2), torch.zeros(3)], dtype=torch.float32),
            torch.nested.nested_tensor([torch.zeros(2), torch.zeros(3)], dtype=torch.float32),
        ),
        (
            torch.nested.nested_tensor([torch.zeros(2), torch.zeros(3)], dtype=torch.float32),
            torch.zeros((2,), dtype=torch.float32),
        ),
        (
            torch.zeros((2,), dtype=torch.float32),
            torch.nested.nested_tensor([torch.zeros(2), torch.zeros(3)], dtype=torch.float32),
        ),
        (
            torch.nested.nested_tensor([torch.zeros(2), torch.zeros(3)], layout=torch.jagged),
            torch.nested.nested_tensor([torch.zeros(2), torch.zeros(3)], layout=torch.jagged),
        ),
        (
            torch.tensor([[0.0, 1.0], [1.0, 0.0]]).to_sparse_coo(),
            torch.tensor([[0.0, 1.0], [1.0, 0.0]]).to_sparse_coo(),
        ),
    ],
)
def test_from_params_rejects_conflicting_nested_and_non_strided_tensor_extra_args(
    nested_val: torch.Tensor, flat_val: torch.Tensor
) -> None:
    assert nested_val is not flat_val
    params = _sampling_params(extra_args={"extra_args": {"noise": nested_val}, "noise": flat_val})

    with pytest.raises(ValueError, match="conflicting 'noise' values in extra_args"):
        OmniDiffusionSamplingParams.from_params(params)


def test_from_params_rejects_non_mapping_extra_args_when_merging_flat_keys() -> None:
    params = _sampling_params(extra_args={"extra_args": "not-a-dict", "other": 99})

    with pytest.raises(TypeError, match="extra_args must be a mapping"):
        OmniDiffusionSamplingParams.from_params(params)


def test_from_params_handles_none_nested_extra_args_with_flat_keys() -> None:
    params = _sampling_params(extra_args={"extra_args": None, "other": 99})

    converted = OmniDiffusionSamplingParams.from_params(params)

    assert converted.extra_args == {"other": 99}


def test_from_params_preserves_nested_attention_schedule_alongside_flat_extra_args() -> None:
    schedule = [{"start": 3, "end": 6, "profile": "sparse"}]
    params = _sampling_params(
        extra_args={
            "extra_args": {"attention_schedule": copy.deepcopy(schedule)},
            "pipeline_specific": "kept",
        },
    )

    converted = OmniDiffusionSamplingParams.from_params(params)
    expected = OmniDiffusionSamplingParams(
        attention_schedule=copy.deepcopy(schedule), extra_args={"pipeline_specific": "kept"}
    )

    assert converted.attention_schedule == expected.attention_schedule
    assert converted.extra_args == {"pipeline_specific": "kept"}


class _Point(NamedTuple):
    x: Any
    y: Any


class _OtherPoint(NamedTuple):
    x: Any
    y: Any


@pytest.mark.parametrize(
    "kind",
    [
        "equal_bool_dict",
        "equal_single_elem_tensor_dict",
        "equal_multi_elem_tensor_list",
        "equal_nested_dict_with_tensor_list",
        "equal_tuple_with_tensor_and_dict",
        "equal_namedtuple_with_tensor",
        "equal_empty_containers",
    ],
)
def test_from_params_accepts_equal_structured_container_extra_args(kind: str) -> None:
    t_single = torch.tensor([1])
    t_multi = torch.arange(2)
    if kind == "equal_bool_dict":
        nested_val: Any = {"enabled": True}
        flat_val: Any = {"enabled": True}
    elif kind == "equal_single_elem_tensor_dict":
        nested_val = {"mask": t_single}
        flat_val = {"mask": t_single.clone()}
    elif kind == "equal_multi_elem_tensor_list":
        nested_val = [t_multi]
        flat_val = [t_multi.clone()]
    elif kind == "equal_nested_dict_with_tensor_list":
        nested_val = {"a": [t_multi]}
        flat_val = {"a": [t_multi.clone()]}
    elif kind == "equal_tuple_with_tensor_and_dict":
        nested_val = (t_multi, {"k": [1, True]})
        flat_val = (t_multi.clone(), {"k": [1, True]})
    elif kind == "equal_namedtuple_with_tensor":
        nested_val = _Point(t_multi, True)
        flat_val = _Point(t_multi.clone(), True)
    else:
        nested_val = {"empty_list": [], "empty_tuple": ()}
        flat_val = {"empty_list": [], "empty_tuple": ()}

    nested = {"custom": nested_val}
    params = _sampling_params(extra_args={"extra_args": nested, "custom": flat_val})

    converted = OmniDiffusionSamplingParams.from_params(params)

    assert list(converted.extra_args.keys()) == ["custom"]
    assert list(nested.keys()) == ["custom"]
    assert nested["custom"] is nested_val


@pytest.mark.parametrize(
    ("nested_val", "flat_val"),
    [
        ({"enabled": True}, {"enabled": 1}),
        ({"enabled": 1}, {"enabled": True}),
        ({"enabled": False}, {"enabled": 0}),
        ({True: "x"}, {1: "x"}),
        ({1: "x"}, {True: "x"}),
        ({False: "x"}, {0: "x"}),
        ({"mask": torch.tensor([1])}, {"mask": 1}),
        ({"mask": 1}, {"mask": torch.tensor([1])}),
        ({"mask": torch.tensor(1)}, {"mask": 1}),
        ({"mask": torch.tensor(True)}, {"mask": True}),
        ([torch.arange(2)], [torch.arange(2) + 1]),
        ({"noise": torch.arange(2)}, {"noise": torch.arange(2) + 1}),
        ({"a": [torch.arange(2)]}, {"a": [torch.arange(2) + 1]}),
        ({"a": 1}, {"a": 1, "b": 2}),
        ({"a": 1}, [("a", 1)]),
        ([1, 2], (1, 2)),
        ((1, 2), [1, 2]),
        ([torch.arange(2)], torch.arange(2)),
        (torch.arange(2), [torch.arange(2)]),
        (_Point(1, 2), (1, 2)),
        ((1, 2), _Point(1, 2)),
        (_Point(1, True), _Point(1, 1)),
        (_Point(1, 2), _OtherPoint(1, 2)),
        ({"deep": {"items": [1, {"flag": True}]}}, {"deep": {"items": [1, {"flag": 1}]}}),
        (
            {"deep": {"items": [1, {"mask": torch.tensor([1])}]}},
            {"deep": {"items": [1, {"mask": 1}]}},
        ),
    ],
)
def test_from_params_rejects_conflicting_structured_container_extra_args(nested_val: Any, flat_val: Any) -> None:
    params = _sampling_params(extra_args={"extra_args": {"custom": nested_val}, "custom": flat_val})

    with pytest.raises(ValueError, match="conflicting 'custom' values in extra_args"):
        OmniDiffusionSamplingParams.from_params(params)
