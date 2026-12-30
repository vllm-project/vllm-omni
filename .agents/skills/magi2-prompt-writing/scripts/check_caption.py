#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Check a MAGI-2 caption before it is sent to the model.

A caption is the JSON object the official prompt templates in ``references/``
ask for. This script holds it to the official response schema and, for a
text-to-video caption, to the template's identifier and timeline rules, which
a schema cannot express. It reads files only: no network, no model.

    python check_caption.py caption.json [--task t2v|i2v]

Exit status 0 means the caption can be sent as the request's prompt.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import regex as re

REFERENCES = Path(__file__).resolve().parent.parent / "references"
TOP_LEVEL_KEYS = {
    "t2v": ("global_layer", "dynamic_layer"),
    "i2v": (
        "global_caption",
        "reference_bank",
        "shot_timeline",
        "audio_event_timeline",
        "visible_text",
        "generation_requirements",
    ),
}
OFFICIAL_DURATION = 10.0

_STAMP = r"(\d{2}):(\d{2}\.\d)"
_RANGE = re.compile(rf"^{_STAMP}-{_STAMP}$")
_POINT = re.compile(rf"^{_STAMP}$")
_TOLERANCE = 1e-6


def detect_task(caption: Any) -> str | None:
    """``t2v`` or ``i2v``, from the top-level keys of ``caption``."""

    if isinstance(caption, dict):
        for task, keys in TOP_LEVEL_KEYS.items():
            if all(key in caption for key in keys):
                return task
    return None


def load_schema(task: str) -> dict[str, Any]:
    return json.loads((REFERENCES / f"{task}.schema.json").read_text(encoding="utf-8"))


def _dicts(value: Any, *path: str) -> list[dict[str, Any]]:
    """The objects at ``path`` under ``value``, going through every item of the lists on the way."""

    found = [value]
    for key in path:
        children = []
        for node in found:
            child = node.get(key) if isinstance(node, dict) else None
            children += child if isinstance(child, list) else [child]
        found = children
    return [node for node in found if isinstance(node, dict)]


def with_optional_keys(caption: Any) -> Any:
    """``caption`` with the keys the text-to-video template lets a caption leave out, as empty strings.

    The response schema is a strict one, in which every key is required; the
    template still names five that are omitted when they do not apply. The
    model reads the same text either way: empty values are not rendered.
    """

    caption = json.loads(json.dumps(caption))
    segments = ("dynamic_layer", "timeline_segments")
    for path, key in (
        (("global_layer", "aesthetics"), "visual_effects"),
        (("global_layer", "camera_cinematography"), "lens_focal_length"),
        ((*segments, "segment_basic_info"), "lighting_delta"),
        ((*segments, "objects", "dynamic_state"), "visible_condition"),
        ((*segments, "causal_events"), "physics"),
    ):
        for node in _dicts(caption, *path):
            node.setdefault(key, "")
    return caption


def schema_errors(caption: Any, task: str) -> list[str]:
    """Where ``caption`` departs from the official response schema of ``task``."""

    try:
        import jsonschema
    except ImportError as exc:  # pragma: no cover - vLLM installs it
        raise SystemExit("check_caption.py needs the jsonschema package: pip install jsonschema") from exc

    validator = jsonschema.Draft202012Validator(load_schema(task))
    errors = sorted(validator.iter_errors(caption), key=lambda error: [str(part) for part in error.absolute_path])
    return [f"{'/'.join(map(str, error.absolute_path)) or '<caption>'}: {error.message}" for error in errors]


def _seconds(minutes: str, seconds: str) -> float:
    return int(minutes) * 60 + float(seconds)


def _span(text: Any) -> tuple[float, float] | None:
    """``MM:SS.s-MM:SS.s`` as (start, end) seconds; a single ``MM:SS.s`` as an instant."""

    if not isinstance(text, str):
        return None
    match = _RANGE.match(text)
    if match:
        start, end = _seconds(*match.groups()[:2]), _seconds(*match.groups()[2:])
        return (start, end) if end >= start else None
    match = _POINT.match(text)
    if match:
        instant = _seconds(*match.groups())
        return instant, instant
    return None


def _sequential(ids: list[str], pattern: str, what: str) -> list[str]:
    expected = [pattern.format(index) for index in range(1, len(ids) + 1)]
    return [] if ids == expected else [f"{what} must be {expected}, in that order; got {ids}"]


def t2v_link_errors(caption: dict[str, Any]) -> list[str]:
    """Violations of the text-to-video template's identifier, link and timeline rules.

    Call it on a caption that passed the schema.
    """

    errors: list[str] = []
    layer = caption["global_layer"]
    objects = [entry["object_id"] for entry in layer["objects_static"]]
    subjects = [entry["subject_id"] for entry in layer["alive_subjects_static"]]
    speakers = set(layer["audio_baseline"]["dialogue"]["speaker_tags"])
    errors += _sequential(objects, "<object {}>", "objects_static ids")
    errors += _sequential(subjects, "<subject {}>", "alive_subjects_static ids")

    duration = float(layer["video_metadata"]["duration"])
    segments = caption["dynamic_layer"]["timeline_segments"]
    if not segments:
        errors.append("timeline_segments is empty")
    cursor = 0.0
    events: list[str] = []
    for number, segment in enumerate(segments, start=1):
        where = f"segment {number}"
        span = _span(segment["segment_basic_info"]["timestamp_range"])
        if span is None or span[0] == span[1]:
            errors.append(f"{where}: timestamp_range must be MM:SS.s-MM:SS.s")
            continue
        if abs(span[0] - cursor) > _TOLERANCE:
            errors.append(f"{where}: starts at {span[0]:g} s, but the timeline had reached {cursor:g} s")
        cursor = span[1]

        def inside(text: Any, field: str, span: tuple[float, float] = span, where: str = where) -> None:
            inner = _span(text)
            if inner is None:
                errors.append(f"{where}: {field} {text!r} is not MM:SS.s or MM:SS.s-MM:SS.s")
            elif inner[0] < span[0] - _TOLERANCE or inner[1] > span[1] + _TOLERANCE:
                errors.append(f"{where}: {field} {text!r} falls outside the segment")

        for entry in segment["objects"]:
            if entry["object_id"] not in objects:
                errors.append(f"{where}: {entry['object_id']!r} is not in objects_static")
            inside(entry["timestamp"], f"object {entry['object_id']} timestamp")
        for entry in segment["alive_subjects"]:
            if entry["subject_id"] not in subjects:
                errors.append(f"{where}: {entry['subject_id']!r} is not in alive_subjects_static")
            inside(entry["timestamp"], f"subject {entry['subject_id']} timestamp")
        for entry in segment["text_render"]:
            inside(entry["timestamp"], f"text_render {entry['text']!r} timestamp")
        for entry in segment["causal_events"]:
            events.append(entry["event_id"])
            inside(entry["timestamp_range"], f"{entry['event_id']} timestamp_range")
        audio = segment["audio"]
        for entry in audio["dialogue_lines"]:
            if entry["speaker"] not in speakers:
                errors.append(f"{where}: speaker {entry['speaker']!r} is not in dialogue.speaker_tags")
            inside(entry["timestamp"], "dialogue timestamp")
        for entry in audio["ambience_deltas"]:
            inside(entry["timestamp_range"], "ambience_deltas timestamp_range")
        for entry in audio["special_audio_events"]:
            inside(entry["timestamp"], "special_audio_events timestamp")

    if segments and abs(cursor - duration) > _TOLERANCE:
        errors.append(f"the timeline ends at {cursor:g} s, but video_metadata.duration is {duration:g} s")
    errors += _sequential(events, "event {}", "causal event ids")
    return errors


def duration_notes(caption: dict[str, Any], task: str) -> list[str]:
    """Remarks that do not make the caption unusable."""

    if task == "t2v":
        duration = float(caption["global_layer"]["video_metadata"]["duration"])
    else:
        ends = [shot["time_range_seconds"][-1] for shot in caption["shot_timeline"] if shot["time_range_seconds"]]
        duration = float(max(ends)) if ends else OFFICIAL_DURATION
    if abs(duration - OFFICIAL_DURATION) > _TOLERANCE:
        return [
            f"the caption covers {duration:g} s, not the templates' {OFFICIAL_DURATION:g} s: "
            f"send the request with seconds={duration:g}"
        ]
    return []


def check(caption: Any, task: str | None = None) -> tuple[str | None, list[str], list[str]]:
    """(task, errors, notes) of ``caption``."""

    task = task or detect_task(caption)
    if task is None:
        expected = " or ".join(str(list(keys)) for keys in TOP_LEVEL_KEYS.values())
        return None, [f"not a MAGI-2 caption: expected a JSON object with the top-level keys {expected}"], []
    if task == "t2v":
        caption = with_optional_keys(caption)
    errors = schema_errors(caption, task)
    if errors:
        return task, errors, []
    if task == "t2v":
        errors = t2v_link_errors(caption)
    return task, errors, duration_notes(caption, task)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a MAGI-2 JSON caption against the official schema and rules.")
    parser.add_argument("caption", help="The JSON caption file.")
    parser.add_argument("--task", choices=sorted(TOP_LEVEL_KEYS), help="Default: found from the caption's keys.")
    args = parser.parse_args(argv)

    try:
        caption = json.loads(Path(args.caption).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"{args.caption}: not valid JSON: {exc}", file=sys.stderr)
        return 1
    task, errors, notes = check(caption, args.task)
    for note in notes:
        print(f"note: {note}")
    if errors:
        print(f"{args.caption}: {len(errors)} problem(s)", file=sys.stderr)
        for error in errors:
            print(f"  {error}", file=sys.stderr)
        return 1
    print(f"{args.caption}: valid {task} caption")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
