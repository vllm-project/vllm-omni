# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fixed-input HTTP comparison, with optional traces after unprofiled measurements."""

import argparse
import asyncio
import hashlib
import io
import json
import os
import statistics
import time
from pathlib import Path

import aiohttp
import numpy as np
import pybase64 as base64
from PIL import Image

from tests.helpers.runtime import OmniServer
from vllm_omni.benchmarks.patch.patch import _add_image_edit_extra_body_to_form, _add_image_edit_input_to_form

MODES = {
    "base": 0,
    "chunk2": 2,
    "chunk4": 4,
    "auto": "auto",
}


def dump(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


async def requests(server, case, fields, image_uri, profile=False):
    records = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as session:
        for index in range(15 + int(profile)):
            label = f"warmup-{index + 1}" if index < 5 else f"measured-{index - 4}"
            is_profile = index == 15
            if is_profile:
                label = "profile"
                async with session.post(
                    f"http://{server.host}:{server.port}/start_profile", json={"profile_prefix": case.name}
                ) as response:
                    response.raise_for_status()
                    dump(case / "profile-start.json", await response.json())
            form = aiohttp.FormData()
            for key in ("model", "prompt", "response_format", "output_format", "stream", "size"):
                form.add_field(key, fields[key])
            extra = {
                key: value
                for key, value in fields.items()
                if key not in ("model", "prompt", "response_format", "output_format", "stream")
            }
            _add_image_edit_extra_body_to_form(form, extra)
            _add_image_edit_input_to_form(form, image_uri)
            request_id = f"qwen-graph-{case.name}-{label}-{time.time_ns()}"
            print("REQUEST_BEGIN", label, request_id, flush=True)
            try:
                started = time.perf_counter()
                async with session.post(
                    f"http://{server.host}:{server.port}/v1/images/edits",
                    data=form,
                    headers={"X-Request-Id": request_id},
                ) as response:
                    body = await response.read()
                    elapsed = time.perf_counter() - started
                    assert response.status == 200, (response.status, body[:2000])
            finally:
                if is_profile:
                    async with session.post(f"http://{server.host}:{server.port}/stop_profile") as response:
                        response.raise_for_status()
                        dump(case / "profile-stop.json", await response.json())
            payload = json.loads(body)
            png = base64.b64decode(payload["data"][0]["b64_json"], validate=True)
            with Image.open(io.BytesIO(png)) as image:
                assert image.size == tuple(map(int, fields["size"].split("x")))
                pixels = np.asarray(image.convert("RGB"))
            (case / f"{label}.png").write_bytes(png)
            record = dict(
                label=label,
                phase="profile" if is_profile else "warmup" if index < 5 else "measured",
                elapsed_s=elapsed,
                pixels_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                request_id=request_id,
                response_metadata={key: value for key, value in payload.items() if key != "data"},
            )
            records.append(record)
            dump(case / "requests.json", records)
            print("REQUEST_COMPLETE", json.dumps(record), flush=True)
    measured = [r["elapsed_s"] for r in records if r["phase"] == "measured"]
    result = dict(
        mean_s=statistics.mean(measured),
        median_s=statistics.median(measured),
        stdev_s=statistics.stdev(measured),
        min_s=min(measured),
        max_s=max(measured),
        first_request_s=records[0]["elapsed_s"],
        warmup_total_s=sum(r["elapsed_s"] for r in records[:5]),
        measured_requests=10,
        image_digests=sorted({r["pixels_sha256"] for r in records}),
    )
    dump(case / "summary.json", result)
    print("SUMMARY", json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="One-case CI server configuration JSON")
    parser.add_argument("--request", type=Path, nargs="+", required=True, help="Fixed request JSONs with form_fields")
    parser.add_argument("--reference", type=Path, required=True, help="Reference image data URI text file")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--execution", choices=("graph", "eager"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", action="store_true", help="Trace one extra request per shape after measurements")
    parser.add_argument(
        "--profile-sizes", nargs="+", help="Limit separate trace requests to these sizes (e.g. 1024x1024)"
    )
    parser.add_argument(
        "--profile-stack", action="store_true", help="Include Python stacks in the separate trace request"
    )
    args = parser.parse_args()
    if os.environ.get("VLLM_OMNI_PACKED_QKV") != "1":
        parser.error("Set VLLM_OMNI_PACKED_QKV=1 for every comparison")
    mode, execution = args.mode, args.execution
    case = args.output / f"{execution}-{mode}"
    case.mkdir(parents=True, exist_ok=False)
    config = json.loads(args.config.read_text(encoding="utf-8"))[0]
    options = dict(config["server_params"]["serve_args"])
    assert options["enable-diffusion-pipeline-profiler"] is False
    assert options["ulysses-a2a-backend"] == "copy_engine"
    options["ulysses-overlap-chunks"] = MODES[mode]
    options["enforce-eager"] = execution == "eager"
    if execution == "graph":
        options["cuda-graph-persistent-decode"] = True
    if args.profile:
        options["profiler-config"] = {
            "profiler": "torch",
            "torch_profiler_dir": str(case / "traces"),
            "torch_profiler_use_gzip": True,
            "torch_profiler_record_shapes": False,
            "torch_profiler_with_stack": args.profile_stack,
            "torch_profiler_with_memory": False,
            "torch_profiler_with_flops": False,
        }
    argv = []
    for key, value in options.items():
        if value is False or value is None:
            continue
        argv.append("--" + key)
        if value is not True:
            argv.append(json.dumps(value, separators=(",", ":")) if isinstance(value, dict) else str(value))
    argv += ["--stage-init-timeout", "1200", "--init-timeout", "1800"]
    cases = [json.loads(path.read_text(encoding="utf-8")) for path in args.request]
    image_uri = args.reference.read_text(encoding="utf-8")
    reference = base64.b64decode(image_uri.partition(",")[2], validate=True)
    reference_sha256 = hashlib.sha256(reference).hexdigest()
    assert all(reference_sha256 == request["reference_sha256"] for request in cases)
    sizes = [request["form_fields"]["size"] for request in cases]
    assert len(set(sizes)) == len(sizes), "Each requested size must have its own result directory"
    if args.profile_sizes and (not args.profile or not set(args.profile_sizes) <= set(sizes)):
        parser.error("--profile-sizes requires --profile and sizes from --request")
    manifest = dict(
        source=Path("SOURCE_SHA").read_text().strip(),
        mode=mode,
        execution=execution,
        argv=argv,
        visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
        reference_sha256=reference_sha256,
        request_files=[str(path) for path in args.request],
        warmup=5,
        measured=10,
        profiler=False,
        profile_requests_per_shape=int(args.profile),
        profile_sizes=args.profile_sizes,
        note="Graph mode also uses existing regional torch.compile. Fixed-input HTTP latency; "
        "First shape starts a fresh server; later shapes reuse it. First request and warmup cost per shape "
        "are reported separately. The base/chunk2/chunk4/auto modes use public configuration. "
        "Fixed chunks and auto may fall back; inspect actual plan logs before attributing a gain to splitting.",
    )
    dump(case / "manifest.json", manifest)
    started = time.perf_counter()
    with OmniServer(config["server_params"]["model"], argv, startup_timeout=1800, use_omni=True) as server:
        manifest["server_startup_s"] = time.perf_counter() - started
        dump(case / "manifest.json", manifest)
        for request in cases:
            fields = request["form_fields"]
            shape_case = case if len(cases) == 1 else case / fields["size"]
            if shape_case != case:
                shape_case.mkdir(exist_ok=False)
            profile = args.profile and (not args.profile_sizes or fields["size"] in args.profile_sizes)
            dump(
                shape_case / "manifest.json",
                dict(manifest, request_fields=fields, profile_requests_per_shape=int(profile)),
            )
            print("CASE_BEGIN", execution, mode, fields["size"], flush=True)
            asyncio.run(requests(server, shape_case, fields, image_uri, profile=profile))
            (shape_case / "complete").write_text("0\n")
    (case / "complete").write_text("0\n")


if __name__ == "__main__":
    main()
