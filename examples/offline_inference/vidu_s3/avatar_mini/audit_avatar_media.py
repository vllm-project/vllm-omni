# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check the container clock and estimate lip sync using Oxford SyncNet v2."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import python_speech_features
import torch
from scipy.ndimage import median_filter

FPS = 25  # SyncNet training geometry, independent of the output clock.
SAMPLE_RATE = 16000
SHIFT = 10


def run(*command):
    env = dict(os.environ)
    env.pop("LD_LIBRARY_PATH", None)
    return subprocess.check_output(command, env=env)


def media_clock(path):
    report = json.loads(run("ffprobe", "-v", "error", "-show_streams", "-show_packets", "-of", "json", str(path)))
    rst = {}
    for kind in ("video", "audio"):
        stream, = [s for s in report["streams"] if s["codec_type"] == kind]
        base = Fraction(stream["time_base"])
        samples = sorted((int(p["pts"]), int(p.get("duration", "0")))
                         for p in report["packets"] if p["stream_index"] == stream["index"])
        pts = [start for start, _ in samples]
        rst[kind] = {
            "first_pts_s": float(pts[0] * base),
            "last_packet_end_s": float((samples[-1][0] + samples[-1][1]) * base),
            "distinct_pts": len(set(pts)),
            "packet_count": len(pts),
        }
        if kind == "video":
            rst[kind].update(width=stream["width"], height=stream["height"],
                             fps=stream["avg_frame_rate"], duration_s=float(Fraction(stream["duration"])))
            rst[kind]["constant_24fps"] = all((b - a) * base == Fraction(1, 24) for a, b in zip(pts, pts[1:]))
        else:
            pcm = run("ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "s16le", "-")
            rst[kind]["pcm_sha256"] = hashlib.sha256(pcm).hexdigest()
            rst[kind]["sample_rate"] = int(stream["sample_rate"])
            rst[kind]["constant_aac_pts"] = all(
                (b - a) * base == Fraction(1024, int(stream["sample_rate"])) for a, b in zip(pts, pts[1:])
            )
    rst["start_skew_ms"] = 1000 * (rst["video"]["first_pts_s"] - rst["audio"]["first_pts_s"])
    rst["end_skew_ms"] = 1000 * (rst["video"]["last_packet_end_s"] - rst["audio"]["last_packet_end_s"])
    return rst


def face_crops(path):
    width, height = 288, 512
    raw = run("ffmpeg", "-v", "error", "-threads", "2", "-i", str(path), "-an", "-filter_threads", "2",
              "-vf", f"fps={FPS},scale={width}:{height}:flags=lanczos", "-pix_fmt", "bgr24", "-f", "rawvideo", "-")
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)
    face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    tracked = []
    for i in range(0, len(frames), 2):
        gray = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        boxes = face.detectMultiScale(gray[:int(height * 0.76)], scaleFactor=1.12, minNeighbors=5, minSize=(32, 32))
        if len(boxes):
            x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
            tracked.append((i, x + w / 2, y + h / 2, max(w, h) / 2))
    if len(tracked) < 20:
        raise ValueError(f"No reliable face track for {path}")
    tracks = np.asarray(tracked)
    params = [median_filter(np.interp(np.arange(len(frames)), tracks[:, 0], tracks[:, j]), size=13)
              for j in (1, 2, 3)]
    crops = np.empty((len(frames), 224, 224, 3), dtype=np.uint8)
    for i, (x, y, size) in enumerate(zip(*params)):
        # Same crop geometry as SyncNet's reference S3FD preprocessing,
        # substituting a tracked OpenCV face box.
        x1, x2 = x - 1.4 * size, x + 1.4 * size
        y1, y2 = y - size, y + 1.8 * size
        matrix = np.array(((224 / (x2 - x1), 0, -224 * x1 / (x2 - x1)),
                           (0, 224 / (y2 - y1), -224 * y1 / (y2 - y1))), dtype=np.float32)
        crops[i] = cv2.warpAffine(frames[i], matrix, (224, 224), borderValue=(110, 110, 110))
    coverage = len(tracks) / ((len(frames) + 1) // 2)
    longest_gap = int(np.diff(np.r_[0, tracks[:, 0], len(frames) - 1]).max())
    return crops, coverage, longest_gap


def best_offset(video, audio, seconds, *, start=0, end=None):
    end = min(end if end is not None else len(video), len(video) - SHIFT)
    indices = torch.arange(max(start, SHIFT), end)
    keys = torch.arange(-SHIFT, SHIFT + 1)
    distances = torch.linalg.vector_norm(video[indices, None, :] - audio[indices[:, None] + keys], dim=-1).mean(0)
    distance, i = distances.min(dim=0)
    return {"time_s": seconds, "count": len(indices), "offset_ms": int(-keys[i]) * 40,
            "confidence": round(float(distances.median() - distance), 3), "distance": round(float(distance), 3)}


@torch.inference_mode()
def score(path, model, device):
    frames, coverage, gap = face_crops(path)
    pcm = run("ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
              "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-")
    pcm = np.frombuffer(pcm, dtype="<i2")
    mfcc = np.ascontiguousarray(python_speech_features.mfcc(pcm, SAMPLE_RATE).T, dtype=np.float32)
    count = min(len(frames), len(pcm) * FPS // SAMPLE_RATE) - 5
    video, audio = [], []
    for start in range(0, count, 16):
        window = range(start, min(count, start + 16))
        v = np.stack([frames[i:i + 5].transpose(3, 0, 1, 2) for i in window]).astype(np.float32)
        a = np.stack([mfcc[:, i * 4:i * 4 + 20] for i in window])
        video.append(model.forward_lip(torch.from_numpy(v).to(device)).cpu())
        audio.append(model.forward_aud(torch.from_numpy(a[:, None]).to(device)).cpu())
    video, audio = torch.cat(video), torch.cat(audio)
    windows = [best_offset(video, audio, [start / FPS, (start + 5 * FPS) / FPS],
                           start=start, end=start + 5 * FPS)
               for start in range(0, count - 4 * FPS, 5 * FPS)]
    return {"resampled_frames": len(frames), "face_detection_coverage": round(coverage, 4),
            "longest_interpolated_gap_ms": gap * 40, "global": best_offset(video, audio, [0, count / FPS]),
            "windows": windows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "npu"), default="cpu")
    parser.add_argument("video", type=Path, nargs="+")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(8)
    sys.path.insert(0, str(args.source))
    from SyncNetModel import S

    if args.device == "npu":
        import torch_npu  # noqa: F401

        torch.npu.set_compile_mode(jit_compile=False)
    model = S().eval()
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not key.endswith("num_batches_tracked") for key in missing):
        raise ValueError(f"Incompatible SyncNet weights: missing={missing} unexpected={unexpected}")
    model.to(args.device)
    seen = {}
    for path in args.video:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest not in seen:
            seen[digest] = {"clock": media_clock(path), "syncnet": score(path, model, args.device)}
        print(json.dumps({"video": str(path), "sha256": digest, **seen[digest]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
