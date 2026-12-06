# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Capture actual full-horizon model outputs, callbacks and videos on one input."""

import argparse
import hashlib
import importlib.metadata
import io
import json
import platform
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, TypedDict
from urllib.parse import urlsplit

import numpy as np
import requests
from PIL import Image


class Channel(TypedDict):
    events: list[dict[str, Any]]
    trace: Path


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--callback-port", type=int, default=39661)
    parser.add_argument("--worker-timeline", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with Image.open(args.input) as im:
        im.convert("RGB").save(args.output / "input_original.png")
        image = im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    image.save(args.output / "input.png")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    png = buffer.getvalue()
    prompt = "put the black bowl in the bottom drawer of the cabinet and close it"
    caption = json.dumps(
        {
            "cinematography": {"framing": "This video contains concatenated views from multiple camera perspectives."},
            "actions": [{"time": "0:00-0:01", "description": prompt + ".", "idle_frame": "0 out of 16."}],
            "duration": "0s",
            "fps": 20.0,
            "resolution": {"H": 256, "W": 256},
            "aspect_ratio": "1,1",
        }
    )
    channels: dict[str, Channel] = {}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            token = urlsplit(self.path).path.rsplit("/", 1)[-1]
            length = int(self.headers.get("Content-Length", "0"))
            event = json.loads(self.rfile.read(length))
            with lock:
                if token not in channels:
                    self.send_response(404)
                    self.end_headers()
                    return
                data = channels[token]
                row = {"received_monotonic_s": time.monotonic(), "event": event}
                data["events"].append(row)
                with data["trace"].open("a") as stream:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    receiver = ThreadingHTTPServer(("127.0.0.1", args.callback_port), Handler)
    thread = threading.Thread(target=receiver.serve_forever, daemon=True)
    thread.start()
    session = requests.Session()
    session.trust_env = False
    session.get(args.worker_url + "/v1/models", timeout=30).raise_for_status()
    cases = {}
    try:
        for video in [False, True]:
            for streaming in [False, True]:
                name = ("video" if video else "action_only") + ("_stream" if streaming else "_sync")
                dest = args.output / name
                dest.mkdir()
                events: list[dict[str, Any]] = []
                token = uuid.uuid4().hex
                if streaming:
                    with lock:
                        channels[token] = {"events": events, "trace": dest / "stream.jsonl"}
                extra = {
                    "policy_profile": "libero10_native_nonstream_v1",
                    "action_mode": "policy",
                    "domain_name": "libero",
                    "raw_action_dim": 10,
                    "action_chunk_size": 16,
                    "image_size": 256,
                    "native_frame_size": [256, 256, 256, 256],
                    "action_time_schedule": "has_euler",
                    "faster_formula": "paper_v3",
                    "faster_alpha": 0.6,
                    "faster_u0": 0.9,
                    "return_video": video,
                }
                if streaming:
                    extra["action_stream"] = {"version": 1, "token": token}
                fields = {
                    "model": args.model,
                    "prompt": caption,
                    "size": "256x256",
                    "num_frames": "17",
                    "fps": "20",
                    "num_inference_steps": "10",
                    "guidance_scale": "1",
                    "flow_shift": "1",
                    "seed": "0",
                    "extra_params": json.dumps(extra),
                }
                save_json(
                    dest / "request.json",
                    {"fields": fields, "extra_params": extra, "input_sha256": hashlib.sha256(png).hexdigest()},
                )
                before = args.worker_timeline.read_text().splitlines() if args.worker_timeline.exists() else []
                started = time.monotonic()
                response = session.post(
                    args.worker_url + "/v1/videos",
                    data=fields,
                    files={"input_reference": ("input.png", png, "image/png")},
                    timeout=60,
                )
                response.raise_for_status()
                save_json(dest / "submission.json", response.json())
                job_url = args.worker_url + "/v1/videos/" + response.json()["id"]
                deadline = time.monotonic() + args.timeout
                while time.monotonic() < deadline:
                    response = session.get(job_url, timeout=30)
                    response.raise_for_status()
                    final = response.json()
                    if final["status"] in {"completed", "failed", "cancelled"}:
                        break
                    time.sleep(0.05)
                else:
                    raise TimeoutError(name)
                save_json(dest / "response.json", final)
                if final["status"] != "completed":
                    raise RuntimeError(final.get("error", final))
                actions = np.asarray(final["action"]["data"], dtype=np.float32)
                assert actions.shape == (16, 10) and np.isfinite(actions).all(), (name, actions.shape)
                np.save(dest / "actions.npy", actions)
                save_json(dest / "actions.json", actions.tolist())
                new_rows = args.worker_timeline.read_text().splitlines()[len(before) :]
                assert len(new_rows) == 1, (name, len(new_rows))
                worker = json.loads(new_rows[0])
                save_json(dest / "worker_trace.json", worker)
                forwards = [e for e in worker["events"] if e["stage"] == "transformer"]
                assert len(forwards) == 10, (name, len(forwards))
                result = {
                    "action_shape": list(actions.shape),
                    "all_finite": True,
                    "transformer_forwards": len(forwards),
                    "elapsed_seconds": time.monotonic() - started,
                    "streaming": streaming,
                    "return_video": video,
                }
                if streaming:
                    indices = [i for r in events for i in r["event"]["action_indices"]]
                    assert sorted(indices) == list(range(16)) and len(set(indices)) == 16, indices
                    merged = np.empty((16, 10), dtype=np.float32)
                    for row in events:
                        e = row["event"]
                        assert e["total_steps"] == 10
                        merged[e["action_indices"]] = e["actions"]
                    error = np.abs(merged - actions)
                    assert float(error.max()) <= 1e-6
                    np.save(dest / "merged_callbacks.npy", merged)
                    result.update(
                        partial_events=len(events),
                        first_ready_step=events[0]["event"]["step"],
                        last_ready_step=events[-1]["event"]["step"],
                        partial_final_max_abs_error=float(error.max()),
                    )
                if video:
                    response = session.get(job_url + "/content", timeout=60)
                    response.raise_for_status()
                    (dest / "video.mp4").write_bytes(response.content)
                    import av

                    with av.open(str(dest / "video.mp4")) as content:
                        frames = list(content.decode(video=0))
                    assert len(frames) == 17
                    result["video"] = {
                        "frames": len(frames),
                        "width": frames[0].width,
                        "height": frames[0].height,
                        "bytes": len(response.content),
                        "sha256": hashlib.sha256(response.content).hexdigest(),
                    }
                cases[name] = {"result": result, "actions": actions}
                save_json(dest / "result.json", result)
                print(name, json.dumps(result), flush=True)
        reference = cases["action_only_sync"]["actions"]
        for name, data in cases.items():
            error = float(np.abs(data["actions"] - reference).max())
            assert error <= 1e-6, (name, error)
            data["result"]["max_abs_error_vs_action_only_sync"] = error
        identity = {
            "revision": args.revision,
            "model": args.model,
            "checkpoint_sha256": {},
            "packages": {
                n: importlib.metadata.version(n)
                for n in ["torch", "torch-npu", "vllm", "vllm-ascend", "diffusers", "transformers"]
            },
            "platform": platform.platform(),
            "input_sha256": hashlib.sha256(png).hexdigest(),
            "evidence_scope": "same-input real-weight functional comparison; no task-success or speedup claim",
        }
        for path in sorted(args.checkpoint_root.rglob("*")):
            if path.is_file() and path.suffix in {".json", ".safetensors"}:
                identity["checkpoint_sha256"][str(path.relative_to(args.checkpoint_root))] = file_sha256(path)
        save_json(args.output / "identity.json", identity)
        save_json(
            args.output / "results.json",
            {"revision": args.revision, "cases": {n: c["result"] for n, c in cases.items()}},
        )
    finally:
        session.close()
        receiver.shutdown()
        receiver.server_close()
        thread.join(timeout=2)


if __name__ == "__main__":
    main()
