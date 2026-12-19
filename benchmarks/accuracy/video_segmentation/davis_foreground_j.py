# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image

from benchmarks.accuracy.common import build_openai_url

DEFAULT_SEQUENCES = {
    "blackswan": "swan",
    "camel": "camel",
    "cows": "cow",
    "dog": "dog",
    "goat": "goat",
    "horsejump-high": "horse",
    "car-shadow": "car",
    "dance-twirl": "person",
    "breakdance": "person",
    "parkour": "person",
}


def decode_rle(rle: dict[str, Any], height: int, width: int) -> np.ndarray:
    runs = np.repeat(np.arange(len(rle["counts"])) % 2 == 1, rle["counts"])
    return runs.reshape((height, width), order="F")


VOID_LABEL = 255


def load_annotation(path: Path) -> tuple[np.ndarray, np.ndarray]:
    labels = np.array(Image.open(path))
    void = labels == VOID_LABEL
    return (labels > 0) & ~void, void


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def count_gt_objects(annotations_dir: Path) -> int:
    labels: set[int] = set()
    for path in annotations_dir.glob("*.png"):
        labels.update(np.unique(np.array(Image.open(path))).tolist())
    labels.discard(0)
    labels.discard(VOID_LABEL)
    return len(labels)


def frame_instances(frame: dict[str, Any]) -> list[tuple[int, float, dict[str, Any]]]:
    return [(instance["id"], instance["score"], instance["mask"]) for instance in frame["instances"]]


def select_top_objects(result: dict[str, Any], count: int) -> set[int]:
    first_score: dict[int, float] = {}
    for frame in result["frames"]:
        for object_id, score, _ in frame_instances(frame):
            first_score.setdefault(object_id, score)
    ranked = sorted(first_score, key=lambda object_id: first_score[object_id], reverse=True)
    return set(ranked[:count])


def predicted_mask(frame: dict[str, Any], height: int, width: int, keep_ids: set[int] | None = None) -> np.ndarray:
    predicted = np.zeros((height, width), dtype=bool)
    for object_id, _, mask in frame_instances(frame):
        if keep_ids is None or object_id in keep_ids:
            predicted |= decode_rle(mask, height, width)
    return predicted


def score_sequence(result: dict[str, Any], annotations_dir: Path, keep_ids: set[int] | None = None) -> list[float]:
    height, width = result["height"], result["width"]
    scores = []
    for frame in result["frames"]:
        truth, void = load_annotation(annotations_dir / f"{frame['frame_index']:05d}.png")
        if not truth.any():
            continue
        scores.append(mask_iou(predicted_mask(frame, height, width, keep_ids) & ~void, truth))
    if not scores:
        raise ValueError(f"no frame with annotated foreground in {annotations_dir}")
    return scores


def _tint(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    out = image.astype(np.float32)
    out[mask] = 0.55 * out[mask] + 0.45 * np.array(color, dtype=np.float32)
    return out.astype(np.uint8)


def save_overlay(
    result: dict[str, Any],
    frames_dir: Path,
    annotations_dir: Path,
    output: Path,
    num_frames: int = 4,
    keep_ids: set[int] | None = None,
) -> None:
    height, width = result["height"], result["width"]
    frames = result["frames"]
    picks = sorted({int(i) for i in np.linspace(0, len(frames) - 1, num_frames)})
    rows = []
    for position in picks:
        frame = frames[position]
        image = np.array(Image.open(frames_dir / f"{frame['frame_index']:05d}.jpg").convert("RGB"))
        truth, _ = load_annotation(annotations_dir / f"{frame['frame_index']:05d}.png")
        rows.append(
            np.concatenate(
                [
                    _tint(image, truth, (0, 255, 0)),
                    _tint(image, predicted_mask(frame, height, width, keep_ids), (255, 0, 0)),
                ],
                axis=1,
            )
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(output, quality=90)


def request_segmentation(
    base_url: str, frames_dir: Path, prompt: str, timeout: int, api_key: str | None = None
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "video.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-framerate",
                "24",
                "-i",
                str(frames_dir / "%05d.jpg"),
                "-c:v",
                "libx264rgb",
                "-crf",
                "0",
                str(video),
            ],
            check=True,
            timeout=timeout,
        )
        with video.open("rb") as handle:
            response = requests.post(
                build_openai_url(base_url, "/videos/segmentations"),
                files={"video": handle},
                data={"prompt": prompt},
                headers={"Authorization": f"Bearer {api_key}"} if api_key else None,
                timeout=timeout,
            )
    response.raise_for_status()
    return response.json()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Foreground J of text-prompted video tracking on DAVIS 2017 via a vllm-omni server."
    )
    parser.add_argument(
        "--davis", type=Path, required=True, help="DAVIS root with JPEGImages/480p and Annotations/480p"
    )
    parser.add_argument("--url", default="http://localhost:8091", help="Server base URL, with or without /v1")
    parser.add_argument(
        "--sequences",
        nargs="+",
        choices=sorted(DEFAULT_SEQUENCES),
        default=list(DEFAULT_SEQUENCES),
        help="Subset of the default sequence-to-prompt mapping",
    )
    parser.add_argument(
        "--match-gt-count",
        action="store_true",
        help="Oracle: also report J keeping only the N highest-scoring objects, N being the annotated object count",
    )
    parser.add_argument("--save-overlays", type=Path, help="Directory for GT (green) vs predicted (red) overlays")
    parser.add_argument("--overlay-threshold", type=float, default=0.5, help="Save overlays for sequences below this J")
    parser.add_argument("--api-key", help="Bearer token for a server started with --api-key")
    parser.add_argument("--timeout", type=int, default=1800)
    return parser.parse_args(argv)


FAILURES = (subprocess.SubprocessError, requests.RequestException, OSError)


def evaluate_sequence(args: argparse.Namespace, name: str) -> tuple[str, float, float | None, list[str]]:
    prompt = DEFAULT_SEQUENCES[name]
    frames_dir = args.davis / "JPEGImages" / "480p" / name
    annotations_dir = args.davis / "Annotations" / "480p" / name
    result = request_segmentation(args.url, frames_dir, prompt, args.timeout, args.api_key)
    sent = len(list(frames_dir.glob("*.jpg")))
    indices = sorted(frame["frame_index"] for frame in result["frames"])
    if indices != list(range(sent)):
        raise ValueError(f"server returned {len(indices)} frames with indices not matching the {sent} frames sent")
    scores = score_sequence(result, annotations_dir)
    mean = float(np.mean(scores))
    row = f"| {name} ({prompt}) | {len(scores)} |"
    keep_ids = None
    oracle_mean = None
    if args.match_gt_count:
        gt_count = count_gt_objects(annotations_dir)
        keep_ids = select_top_objects(result, gt_count)
        oracle_mean = float(np.mean(score_sequence(result, annotations_dir, keep_ids)))
        row += f" {gt_count} | {len(result['objects'])} | {mean:.3f} | {oracle_mean:.3f} |"
    else:
        row += f" {mean:.3f} |"
    saved: list[str] = []
    if args.save_overlays and mean < args.overlay_threshold:
        output = args.save_overlays / f"{name}_{prompt}_J{mean:.3f}.jpg"
        try:
            save_overlay(result, frames_dir, annotations_dir, output)
            saved.append(str(output))
            if keep_ids is not None:
                oracle_output = output.with_name(f"{output.stem}_oracle.jpg")
                save_overlay(result, frames_dir, annotations_dir, oracle_output, keep_ids=keep_ids)
                saved.append(str(oracle_output))
        except OSError as error:
            print(f"{name}: overlay not written: {error}", file=sys.stderr)
    return row, mean, oracle_mean, saved


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if shutil.which("ffmpeg") is None:
        print("ffmpeg is required to pack DAVIS frames into a video", file=sys.stderr)
        return 2
    header = "| Sequence (prompt) | Frames | Foreground J |"
    if args.match_gt_count:
        header = (
            "| Sequence (prompt) | Frames | GT objects | Returned objects | Foreground J | J, top-N by score (oracle) |"
        )
    columns = header.count("|") - 1
    print(f"{header}\n{'|---' * columns}|")
    means: list[float] = []
    oracle_means: list[float] = []
    saved: list[str] = []
    failed: list[str] = []
    for name in args.sequences:
        try:
            row, mean, oracle_mean, paths = evaluate_sequence(args, name)
        except FAILURES as error:
            failed.append(name)
            print(f"| {name} ({DEFAULT_SEQUENCES[name]}) | failed |{' |' * (columns - 2)}", flush=True)
            print(f"{name}: {type(error).__name__}: {error}", file=sys.stderr)
            continue
        means.append(mean)
        if oracle_mean is not None:
            oracle_means.append(oracle_mean)
        saved.extend(paths)
        print(row, flush=True)
    if means:
        label = f"Mean of {len(means)}" + (f", {len(failed)} failed" if failed else "")
        summary = f"| **{label}** | | "
        if args.match_gt_count:
            summary += f"| | **{np.mean(means):.3f}** | **{np.mean(oracle_means):.3f}** |"
        else:
            summary += f"**{np.mean(means):.3f}** |"
        print(summary)
    for path in saved:
        print(f"overlay: {path}")
    if failed:
        print(f"failed sequences: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0
