# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Find reencoded or time-shifted overlapping video content before splitting."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks.qwen3_omni.history_policy.data import digest, write_json

PROTOCOL = "rgb16-1fps-overlap60-rmse6-motion097-v1"


def fingerprint(root: Path, case: dict) -> np.ndarray:
    cache = root / "source-signatures" / case["id"]
    identity = hashlib.sha256(json.dumps([(f["time_s"], f["sha256"]) for f in case["frames"]]).encode()).hexdigest()
    array_path, meta_path = cache.with_suffix(".npy"), cache.with_suffix(".json")
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text())
        if (
            metadata["protocol"] != PROTOCOL
            or metadata["input_sha256"] != identity
            or digest(array_path) != metadata["array_sha256"]
        ):
            raise ValueError("Frozen source fingerprint changed")
        return np.load(array_path, allow_pickle=False)
    arrays = []
    for frame in case["frames"]:
        with Image.open(root / frame["path"]) as image:
            arrays.append(np.asarray(image.convert("RGB").resize((16, 16)), dtype=np.uint8))
    result = np.stack(arrays)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(array_path, result, allow_pickle=False)
    write_json(meta_path, {"protocol": PROTOCOL, "input_sha256": identity, "array_sha256": digest(array_path)})
    return result


def overlap(first: np.ndarray, second: np.ndarray) -> dict | None:
    """Require at least 60 matching seconds AND matching temporal changes.

    Low frame distance alone can confuse different matches on the same court.
    Every tenth frame proposes offsets against every second of the other clip;
    the full 1 fps overlap then verifies those offsets, including non-multiples
    of ten. This detects shared visible content, not original upload identity.
    """
    if min(len(first), len(second)) < 60:
        return None
    a, b = first.reshape(len(first), -1).astype(np.float32), second.reshape(len(second), -1).astype(np.float32)
    positions = np.arange(0, len(a), 10)
    coarse = a[positions]
    errors = (coarse * coarse).mean(1)[:, None] + (b * b).mean(1)[None, :]
    errors -= 2 * np.einsum("ik,jk->ij", coarse, b, optimize=False) / a.shape[1]
    rows, columns = np.where(errors <= 36)
    shifts = columns - positions[rows]
    values, counts = np.unique(shifts, return_counts=True)
    order = sorted(zip(values.tolist(), counts.tolist()), key=lambda value: (-value[1], abs(value[0])))
    for shift, votes in order[:10]:
        if votes < 6:
            continue
        start_a, start_b = max(0, -shift), max(0, shift)
        size = min(len(a) - start_a, len(b) - start_b)
        if size < 60:
            continue
        left, right = a[start_a : start_a + size], b[start_b : start_b + size]
        mse = float(np.mean((left - right) ** 2))
        if mse > 36:
            continue
        delta_a, delta_b = np.diff(left, axis=0), np.diff(right, axis=0)
        motion_a, motion_b = float(np.linalg.norm(delta_a)), float(np.linalg.norm(delta_b))
        energy = motion_a * motion_b
        correlation = max(-1.0, min(1.0, float(np.sum(delta_a * delta_b) / energy))) if energy else 0.0
        if correlation >= 0.97 or (max(motion_a, motion_b) == 0 and mse <= 1):
            return {
                "second_offset_s": shift,
                "overlap_s": size,
                "rmse": float(np.sqrt(mse)),
                "motion_correlation": correlation,
            }
    return None


class SourceGroups:
    """A split-level registry; confirmed overlaps never cross the split."""

    def __init__(self, root: Path):
        self.root = root
        self.references: list[tuple[str, str, np.ndarray]] = []

    def identify(self, case: dict) -> tuple[str, list[dict]]:
        signature = fingerprint(self.root, case)
        matches = []
        groups = set()
        for video_id, group, prior in self.references:
            evidence = overlap(prior, signature)
            if evidence is not None:
                matches.append({"video_id": video_id, "source_group": group, **evidence})
                groups.add(group)
        if len(groups) > 1:
            raise ValueError("A new source bridges previously distinct content groups; review before freezing")
        group = next(iter(groups)) if groups else case["id"]
        self.references.append((case["id"], group, signature))
        return group, matches
