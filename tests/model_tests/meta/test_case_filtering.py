# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from tests.model_tests import case_filtering
from tests.model_tests.config_types import ModelAccs, ModelTypeMarker

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("test_group", "cards_mark", "other_cards_mark"),
    [
        ([ModelAccs.HSDP], "cards_2", "cards_4"),
        ([ModelAccs.PIPELINE_PARALLEL], "cards_2", "cards_4"),
        ([ModelAccs.CFG_PARALLEL, ModelAccs.TENSOR_PARALLEL], "cards_4", "cards_2"),
    ],
)
def test_multigpu_groups_keep_cuda_marks_and_add_rocm(monkeypatch, test_group, cards_mark, other_cards_mark):
    class FourDeviceForeignPlatform:
        @staticmethod
        def device_count() -> int:
            return 4

        @staticmethod
        def is_cuda() -> bool:
            return False

    monkeypatch.setattr(case_filtering, "current_omni_platform", FourDeviceForeignPlatform())

    marks = case_filtering.get_test_group_marks(
        "ProbePipeline",
        test_group,
        model_marks=None,
        model_type_marker=ModelTypeMarker.DIFFUSION,
    )
    names = {mark.name for mark in marks}

    assert names >= {
        "full_model",
        "diffusion",
        "L4",
        "B200",
        "cuda",
        "MI325",
        "rocm",
        cards_mark,
    }
    assert other_cards_mark not in names


def test_unqualified_multigpu_model_keeps_cuda_marks_without_rocm(monkeypatch):
    class FourDeviceForeignPlatform:
        @staticmethod
        def device_count() -> int:
            return 4

        @staticmethod
        def is_cuda() -> bool:
            return False

    monkeypatch.setattr(case_filtering, "current_omni_platform", FourDeviceForeignPlatform())

    marks = case_filtering.get_test_group_marks(
        "LTX2Pipeline",
        [ModelAccs.CFG_PARALLEL, ModelAccs.TENSOR_PARALLEL],
        model_marks=None,
        model_type_marker=ModelTypeMarker.DIFFUSION,
        rocm_multigpu=False,
    )
    names = {mark.name for mark in marks}

    assert names >= {"full_model", "diffusion", "L4", "B200", "cuda", "cards_4"}
    assert names.isdisjoint({"MI325", "rocm"})


def test_single_device_groups_add_rocm_at_the_cuda_card_count(monkeypatch):
    class OneDeviceForeignPlatform:
        @staticmethod
        def device_count() -> int:
            return 1

        @staticmethod
        def is_cuda() -> bool:
            return False

    monkeypatch.setattr(
        case_filtering,
        "current_omni_platform",
        OneDeviceForeignPlatform(),
    )

    for test_group in (None, [ModelAccs.CPU_OFFLOAD], [ModelAccs.TEA_CACHE]):
        marks = case_filtering.get_test_group_marks(
            "ProbePipeline",
            test_group,
            model_marks=None,
            model_type_marker=ModelTypeMarker.DIFFUSION,
        )
        names = {mark.name for mark in marks}

        assert names >= {
            "core_model",
            "diffusion",
            "L4",
            "cuda",
            "MI325",
            "rocm",
            "cards_1",
        }
        assert names.isdisjoint({"full_model", "cards_2", "B200"})


def test_unqualified_single_device_model_keeps_cuda_marks_without_rocm(monkeypatch):
    class OneDeviceForeignPlatform:
        @staticmethod
        def device_count() -> int:
            return 1

        @staticmethod
        def is_cuda() -> bool:
            return False

    monkeypatch.setattr(
        case_filtering,
        "current_omni_platform",
        OneDeviceForeignPlatform(),
    )

    marks = case_filtering.get_test_group_marks(
        "LTX2Pipeline",
        None,
        model_marks=None,
        model_type_marker=ModelTypeMarker.DIFFUSION,
        rocm_base=False,
    )
    names = {mark.name for mark in marks}

    assert names >= {"core_model", "diffusion", "L4", "cuda", "cards_1"}
    assert names.isdisjoint({"MI325", "rocm", "full_model"})


@pytest.mark.parametrize("model_type", [ModelTypeMarker.OMNI, ModelTypeMarker.TTS])
def test_non_diffusion_models_reject_tea_cache(model_type):
    acceleration = ModelAccs.TEA_CACHE
    with pytest.raises(ValueError) as exc:
        case_filtering.get_test_group_marks(
            model_name="ProbeModel",
            test_group=[acceleration],
            model_marks=None,
            model_type_marker=model_type,
        )

    message = str(exc.value)
    assert "requires diffusion" in message and acceleration in message
