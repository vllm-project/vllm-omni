# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The MAGI-2 prompt-writing skill: its official references are intact and its caption check holds the rules."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]

ROOT = Path(__file__).resolve().parents[4]
SKILL = ROOT / ".agents/skills/magi2-prompt-writing"
REFERENCES = SKILL / "references"
# Upstream bytes; see .agents/skills/MAGI2-SOURCES.md.
UPSTREAM_SHA256 = {
    "t2v.md": "7a8dd341e81f108ce5aaa9821a542c50023d0fd1a91f37ad75a8dd4f2bc7bae2",
    "i2v.md": "54b50f653edc7d4e32b4ac00af20eb640b269d09d95b35e45699676ef24e57e1",
    "example-t2v.json": "55993cb36b39c4e06e44a211c9c55192ab2f3915cc351933f818cb521311b193",
}


@pytest.fixture(scope="module")
def checker():
    spec = importlib.util.spec_from_file_location("magi2_check_caption", SKILL / "scripts/check_caption.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def example() -> dict:
    return json.loads((REFERENCES / "example-t2v.json").read_text(encoding="utf-8"))


def _segments(caption: dict) -> list[dict]:
    return caption["dynamic_layer"]["timeline_segments"]


def _i2v_caption() -> dict:
    return {
        "global_caption": {
            "core_caption": "A fox in snow turns its head as the camera pushes in.",
            "format_and_structure": "One continuous 10-second shot.",
            "narrative_and_emotional_design": "Quiet and alert.",
            "visual_design": "Soft overcast daylight on fresh snow.",
            "audio_design": "Light wind.",
            "continuity_requirements": ["The fox keeps its coat markings."],
        },
        "reference_bank": [
            {
                "reference_identifier": "subject_1",
                "reference_type": "character",
                "label": "fox",
                "role": "main subject",
                "description": "A red fox standing in snow.",
                "appearance_or_design": "Rust coat, white chest, black legs.",
            }
        ],
        "shot_timeline": [
            {
                "shot_identifier": "shot_1",
                "time_range_seconds": [0.0, 10.0],
                "scene_reference_identifier": "",
                "shot_caption": "The fox turns its head toward the camera.",
                "camera_lighting_and_composition": "Slow push-in, fox centered.",
                "motion_and_physical_logic": "The head turns once and settles; fur moves with the wind.",
                "reference_identifiers": ["subject_1"],
                "audio_event_identifiers": [],
            }
        ],
        "audio_event_timeline": [],
        "visible_text": [],
        "generation_requirements": ["Keep the first frame's lighting."],
    }


def test_the_skill_is_discoverable_by_both_agent_layouts():
    link = ROOT / ".claude/skills/magi2-prompt-writing"
    assert link.is_symlink()
    assert link.resolve() == SKILL.resolve()
    header = (SKILL / "SKILL.md").read_text(encoding="utf-8").split("---")[1]
    assert "name: magi2-prompt-writing" in header
    assert "description:" in header


def test_official_references_keep_their_upstream_bytes():
    for name, digest in UPSTREAM_SHA256.items():
        assert hashlib.sha256((REFERENCES / name).read_bytes()).hexdigest() == digest, name


@pytest.mark.parametrize("task", ["t2v", "i2v"])
def test_templates_take_the_prompt_and_schemas_name_the_caption_keys(checker, task):
    template = (REFERENCES / f"{task}.md").read_text(encoding="utf-8")
    assert template.count("{user_input_text}") == 1
    assert template.count("{variation_seed}") == 1

    schema = checker.load_schema(task)
    assert tuple(schema["required"]) == checker.TOP_LEVEL_KEYS[task]
    assert schema["additionalProperties"] is False


def test_official_t2v_sample_passes_validation(checker, example):
    assert checker.check(example) == ("t2v", [], [])


def test_only_the_keys_the_template_calls_optional_may_be_left_out(checker, example):
    # The sample leaves out visual_effects, lighting_delta and visible_condition.
    assert "visual_effects" not in example["global_layer"]["aesthetics"]
    full = checker.with_optional_keys(example)
    assert full["global_layer"]["aesthetics"]["visual_effects"] == ""
    assert _segments(full)[0]["segment_basic_info"]["lighting_delta"] == ""
    assert "visual_effects" not in example["global_layer"]["aesthetics"]

    del example["global_layer"]["context"]
    _, errors, _ = checker.check(example)
    assert errors == ["global_layer: 'context' is a required property"]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda c: _segments(c)[1]["objects"][0].update(object_id="<object 2>"),
            "'<object 2>' is not in objects_static",
        ),
        (
            lambda c: _segments(c)[0]["alive_subjects"][0].update(subject_id="<subject 9>"),
            "not in alive_subjects_static",
        ),
        (lambda c: c["global_layer"]["objects_static"][0].update(object_id="<cup>"), "objects_static ids must be"),
        (lambda c: _segments(c)[1]["audio"]["dialogue_lines"][0].update(speaker="Narrator"), "speaker 'Narrator'"),
        (lambda c: _segments(c)[0]["causal_events"][0].update(event_id="event 2"), "causal event ids must be"),
        (lambda c: _segments(c)[1]["segment_basic_info"].update(timestamp_range="00:06.0-00:10.0"), "starts at 6 s"),
        (lambda c: _segments(c)[1]["segment_basic_info"].update(timestamp_range="5-10"), "must be MM:SS.s-MM:SS.s"),
        (
            lambda c: _segments(c)[0]["audio"]["special_audio_events"][0].update(timestamp="00:07.0"),
            "outside the segment",
        ),
        (lambda c: c["global_layer"]["video_metadata"].update(duration=8.0), "the timeline ends at 10 s"),
        (lambda c: c["global_layer"].update(notes="extra"), "Additional properties are not allowed"),
    ],
)
def test_captions_that_break_the_template_rules_are_rejected(checker, example, mutate, message):
    mutate(example)
    task, errors, _ = checker.check(example)
    assert task == "t2v"
    assert any(message in error for error in errors), errors


def test_a_caption_for_another_clip_length_is_valid_and_says_so(checker, example):
    example["global_layer"]["video_metadata"]["duration"] = 5.0
    del _segments(example)[1]
    task, errors, notes = checker.check(example)
    assert (task, errors) == ("t2v", [])
    assert notes == ["the caption covers 5 s, not the templates' 10 s: send the request with seconds=5"]


def test_image_to_video_captions_are_held_to_their_own_schema(checker):
    caption = _i2v_caption()
    assert checker.check(caption) == ("i2v", [], [])

    broken = copy.deepcopy(caption)
    broken["shot_timeline"][0]["time_range_seconds"] = "0-10"
    _, errors, _ = checker.check(broken)
    assert errors and errors[0].startswith("shot_timeline/0/time_range_seconds")


def test_the_command_line_reports_problems_with_a_failing_status(checker, example, tmp_path, capsys):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(example), encoding="utf-8")
    assert checker.main([str(good)]) == 0
    assert "valid t2v caption" in capsys.readouterr().out

    not_a_caption = tmp_path / "plain.json"
    not_a_caption.write_text(json.dumps({"prompt": "a fox"}), encoding="utf-8")
    assert checker.main([str(not_a_caption)]) == 1
    assert "not a MAGI-2 caption" in capsys.readouterr().err

    not_json = tmp_path / "broken.json"
    not_json.write_text("{", encoding="utf-8")
    assert checker.main([str(not_json)]) == 1
    assert "not valid JSON" in capsys.readouterr().err
