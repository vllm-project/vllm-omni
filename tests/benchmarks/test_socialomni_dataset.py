# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from pathlib import Path

import pytest

from benchmarks.socialomni import dataset as socialomni
from benchmarks.socialomni.dataset import (
    inspect_socialomni_dataset,
    load_socialomni_level1_samples,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _level1(sample_id: str, video: str, consistency: str) -> dict[str, object]:
    return {
        "id": sample_id,
        "video_path": video,
        "question": "Who is speaking?",
        "options": ["A. one", "B. two", "C. three", "D. four"],
        "correct_answer": "A",
        "metadata": {"consistency": consistency},
    }


@pytest.mark.parametrize("max_samples", [None, 0], ids=["empty-annotations", "zero-limit"])
def test_level1_rejects_empty_selection(tmp_path: Path, max_samples: int | None) -> None:
    rows = [] if max_samples is None else [_level1("first", "first.mp4", "consistent")]
    _write(tmp_path / "data" / "level_1" / "dataset.json", rows)
    with pytest.raises(ValueError, match="empty selection"):
        load_socialomni_level1_samples(tmp_path, max_samples=max_samples)


def test_loaders_preserve_nested_paths_and_mini_groups(tmp_path: Path) -> None:
    level1 = tmp_path / "data" / "level_1"
    for path in (
        level1 / "videos" / "nested" / "visible.mp4",
        level1 / "videos" / "mismatch.mp4",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    _write(
        level1 / "dataset.json",
        [
            _level1("visible", "nested/visible.mp4", "consistent"),
            _level1("mismatch", "mismatch.mp4", "inconsistent"),
        ],
    )
    first = load_socialomni_level1_samples(tmp_path, mini=True)

    assert [sample.sample_id for sample in first] == ["visible", "mismatch"]
    assert Path(first[0].video_path).relative_to(tmp_path).as_posix().endswith("videos/nested/visible.mp4")


def test_mini_requires_only_selected_media(tmp_path: Path) -> None:
    directory = tmp_path / "data" / "level_1"
    metadata = directory / "dataset.json"
    rows = [
        _level1("first", "first.mp4", "consistent"),
        _level1("second", "second.mp4", "inconsistent"),
        _level1("unused", "missing.mp4", "consistent"),
    ]
    loader = load_socialomni_level1_samples
    path_key, id_key = "video_path", "id"
    videos = directory / "videos"
    videos.mkdir(parents=True)
    (videos / "first.mp4").touch()
    (videos / "second.mp4").touch()
    _write(metadata, rows)

    assert [sample.sample_id for sample in loader(tmp_path, mini=True)] == ["first", "second"]
    with pytest.raises(FileNotFoundError, match="missing.mp4"):
        loader(tmp_path)
    (videos / "second.mp4").unlink()
    with pytest.raises(FileNotFoundError, match="second.mp4"):
        loader(tmp_path, mini=True)
    (videos / "second.mp4").touch()

    rows[-1][path_key] = "../escape.mp4"
    _write(metadata, rows)
    with pytest.raises(ValueError, match="unsafe"):
        loader(tmp_path, mini=True)
    rows[-1][path_key] = "missing.mp4"
    rows[-1][id_key] = "first"
    _write(metadata, rows)
    with pytest.raises(ValueError, match="Duplicate"):
        loader(tmp_path, mini=True)
    rows[-1][id_key] = "unused"
    rows[-1]["question"] = ""
    _write(metadata, rows)
    with pytest.raises(ValueError, match="non-empty"):
        loader(tmp_path, mini=True)


def test_inspect_dataset_matches_expected_metadata_hashes(tmp_path: Path, monkeypatch) -> None:
    level1 = tmp_path / "data" / "level_1" / "dataset.json"
    _write(level1, [])
    expected_metadata = {
        "level1": socialomni._sha256(level1),
    }
    monkeypatch.setattr(socialomni, "SOCIALOMNI_METADATA_SHA256", expected_metadata)

    identity = inspect_socialomni_dataset(tmp_path, ("level1",))

    assert identity["metadata_sha256"] == expected_metadata
    assert identity["verification_scope"] == "metadata_only"
    assert identity["metadata_matches_expected_revision"] is True


def test_inspect_dataset_rejects_modified_metadata_as_expected_revision(tmp_path: Path, monkeypatch) -> None:
    metadata = tmp_path / "data" / "level_1" / "dataset.json"
    _write(metadata, [])
    monkeypatch.setattr(socialomni, "SOCIALOMNI_METADATA_SHA256", {"level1": "0" * 64})

    identity = inspect_socialomni_dataset(tmp_path, ("level1",))

    assert identity["metadata_matches_expected_revision"] is False


@pytest.mark.parametrize("video", ["../escape.mp4", "/tmp/escape.mp4", "level_2/x.mp4"])
def test_level1_rejects_path_escape(tmp_path: Path, video: str) -> None:
    level = tmp_path / "data" / "level_1"
    _write(level / "dataset.json", [_level1("bad", video, "consistent")])
    with pytest.raises(ValueError, match="unsafe|wrong"):
        load_socialomni_level1_samples(tmp_path)


def test_level1_rejects_symlink_escape(tmp_path: Path) -> None:
    outside = tmp_path / "outside.mp4"
    outside.touch()
    level = tmp_path / "data" / "level_1"
    videos = level / "videos"
    videos.mkdir(parents=True)
    (videos / "escape.mp4").symlink_to(outside)
    _write(level / "dataset.json", [_level1("bad", "escape.mp4", "consistent")])
    with pytest.raises(ValueError, match="escapes"):
        load_socialomni_level1_samples(tmp_path)
