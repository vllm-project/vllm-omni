# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Serial EP8 requests. Save server timings, clips and actual dispatch counts."""

import hashlib
import json
import os
import time
from pathlib import Path

import requests

PROMPT = (
    "An airport departure board updates above a busy terminal. "
    "The letters flip as a boarding announcement echoes through the hall."
)


def main():
    out = Path(os.environ["MAGI2_BENCH_OUT"])
    url = f"http://127.0.0.1:{int(os.environ['PORT'])}/v1/videos"
    session = requests.Session()
    session.trust_env = False
    results = []
    duration = int(os.environ.get("MAGI2_SECONDS", "4"))
    for name in ("warmup", "warm1", "warm2"):
        (out / "active").write_text(name)
        fields = dict(prompt=PROMPT, seed=42, fps=25, seconds=duration, size="1280x720", num_inference_steps=16)
        print("START", name, time.time(), flush=True)
        response = session.post(url, files={k: (None, str(v)) for k, v in fields.items()}, timeout=1500)
        response.raise_for_status()
        job = response.json()
        job_url = url + "/" + job["id"]
        deadline = time.monotonic() + 1500
        while job["status"] in ("queued", "in_progress", "pending", "running"):
            if time.monotonic() >= deadline:
                raise TimeoutError(name)
            time.sleep(0.25)
            status = session.get(job_url, timeout=60)
            status.raise_for_status()
            job = status.json()
        if job["status"] != "completed":
            raise RuntimeError(job)
        response = session.get(job_url + "/content", timeout=120)
        response.raise_for_status()
        clip = response.content
        if clip[4:8] != b"ftyp" or job["size"] != fields["size"] or float(job["fps"]) != fields["fps"]:
            raise RuntimeError("Unexpected media format")
        (out / (name + ".mp4")).write_bytes(clip)
        ranks = [json.loads((out / f"{name}.rank{i}.json").read_text()) for i in range(8)]
        if any(
            r["rank"] != i or r["name"] != name or r["mode"] != os.environ["MAGI2_BENCH_MODE"]
            for i, r in enumerate(ranks)
        ):
            raise RuntimeError("Inconsistent rank records")
        record = dict(
            name=name,
            request=fields,
            frames=job["num_frames"],
            sha256=hashlib.sha256(clip).hexdigest(),
            inference_s=job["inference_time_s"],
            stages=job.get("stage_durations"),
            ranks=ranks,
        )
        results.append(record)
        (out / "requests.json").write_text(json.dumps(results, indent=2, allow_nan=False))
        (out / "active").unlink()
        print("DONE", name, record["inference_s"], record["frames"], ranks[0], flush=True)


if __name__ == "__main__":
    main()
